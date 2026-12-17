# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Short-lived immutable prompt buffers for co-located AgentX producers."""

import hashlib
import mmap
import os
from array import array
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import regex as re


class PromptStore(ExitStack):
    def __init__(self):
        super().__init__()
        self.digests = {}
        self.nbytes = 0
        self.write_seconds = 0

    def publish(self, rid, tokens):
        data = array("I", tokens)
        digest = hashlib.sha256(data).hexdigest()
        path = path_for(rid)
        begin = monotonic()
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o400)
        self.callback(path.unlink)
        with os.fdopen(fd, "wb") as file:
            data.tofile(file)
        self.write_seconds += monotonic() - begin
        self.nbytes += len(data) * data.itemsize
        self.digests[rid] = digest
        return digest


def path_for(rid):
    if not re.fullmatch(r"fx(?:08|16|32)[0-9a-f]{12}[0-9]{3}", rid):
        raise ValueError("Invalid cohort ID")
    return Path("/dev/shm") / f"agentx-{Path(os.environ['WORK']).name}-{rid}"


def read_prompt(rid, digest):
    fd = os.open(path_for(rid), os.O_RDONLY | os.O_NOFOLLOW)
    if not 0 < os.fstat(fd).st_size <= 142000 * 4:
        os.close(fd)
        raise ValueError("Invalid prompt size")
    with (
        os.fdopen(fd, "rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        if len(data) % 4 or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Invalid prompt buffer")
        return memoryview(data).cast("I").tolist()


class LocalPrompts:
    """Serve a compact reference through the usual completion handler."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/agentx/completions":
            return await self.app(scope, receive, send)

        from fastapi import Request
        from fastapi.responses import JSONResponse

        from vllm.entrypoints.openai.completion.api_router import create_completion
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest

        raw = Request(scope, receive)
        try:
            body = await raw.json()
            rid = raw.headers["x-request-id"]
            if raw.method != "POST" or body["cache_salt"] != rid:
                raise ValueError("Invalid request")
            body["prompt"] = read_prompt(rid, body.pop("prompt_sha256"))
            request = CompletionRequest.model_validate(body)
        except (KeyError, TypeError, ValueError, OSError):
            response = JSONResponse({"error": "Invalid prompt reference"}, 400)
        else:
            response = await create_completion(request, raw)
        if response is not None:
            await response(scope, receive, send)
