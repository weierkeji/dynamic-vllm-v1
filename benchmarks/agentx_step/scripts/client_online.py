# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A local router retains one client future per request across the handoff."""

import asyncio
import hashlib
import json
import os
import socket
import sys
from array import array
from pathlib import Path
from time import monotonic as now
from uuid import uuid4

import ctrl
from aiohttp import ClientSession, ClientTimeout, TCPConnector

work = Path(os.environ["WORK"])
node = ctrl.node
cut = 27648
ports = ctrl.ports


async def api(session, port, path, body, key=None):
    async with session.post(
        f"http://127.0.0.1:{port}" + "/" + path,
        headers={"X-Request-Id": key or uuid4().hex},
        json=body,
    ) as res:
        result = await res.json()
        if res.status != 200:
            raise ValueError((path, res.status))
        if path.endswith("/completions"):
            result["post_bytes"] = int(res.request_info.headers["Content-Length"])
        return result


async def rpc(cp, op, **kw):
    return await asyncio.to_thread(ctrl.rpc, cp, op, **kw)


def dump(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data))
    temp.replace(path)


async def samples(s, cp):
    prompts = json.loads((work / "agentx-tokens.json").read_bytes())
    if len(prompts) not in (8, 16, 32) or any(
        not isinstance(ids, list)
        or not cut + 512 < len(ids) <= 141992
        or not all(type(t) is int and 0 <= t < 2**32 for t in ids)
        for ids in prompts
    ):
        raise ValueError("Invalid isolated prefill batch")
    return prompts


class Events:
    def __init__(self):
        self.log = []
        self.queues = {}
        self.path = work / "switch.sock"

    def __enter__(self):
        self.path.unlink(missing_ok=True)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(str(self.path))
        self.sock.setblocking(False)
        self.listener = asyncio.create_task(self.receive())
        return self

    async def receive(self):
        while True:
            body = await asyncio.get_running_loop().sock_recv(self.sock, 100000)
            item = json.loads(body)
            item["received"] = now()
            key = (item["label"], item["event"])
            self.log.append(item)
            self.queues.setdefault(key, asyncio.Queue()).put_nowait(item)

    async def wait(self, cp, label, event):
        queue = self.queues.setdefault((label, event), asyncio.Queue())
        rows = [await asyncio.wait_for(queue.get(), 300) for _ in ports[cp]]
        assert sorted(r["port"] for r in rows) == ports[cp]
        return rows

    def release(self, cp, *, cancel=False):
        for port in ports[cp]:
            self.sock.sendto(b"cancel" if cancel else b"release", f"{self.path}.{port}")

    def __exit__(self, *args):
        self.listener.cancel()
        self.sock.close()
        self.path.unlink(missing_ok=True)
        for path in work.glob("run-18*"):
            path.unlink()


async def infer(s, port, ids, rid, output, digest=None):
    body = dict(
        model="glm-flash",
        add_special_tokens=False,
        temperature=0,
        ignore_eos=True,
        max_tokens=output,
        cache_salt=rid,
        return_token_ids=True,
        logprobs=5,
    )
    if digest is None:
        body["prompt"] = ids
        path = "v1/completions"
    else:
        body["prompt_sha256"] = digest
        path = "agentx/completions"
    response = await api(s, port, path, body, rid)
    choice = response["choices"][0]
    probs = choice.get("logprobs") or {}
    return dict(
        rid=rid,
        port=port,
        post_bytes=response["post_bytes"],
        end=now(),
        reason=choice["finish_reason"],
        tokens=choice.get("token_ids"),
        count=response["usage"]["prompt_tokens"],
        top=probs.get("top_logprobs"),
        score=probs.get("token_logprobs"),
    )


def enqueue(
    s,
    cp,
    label,
    prompts,
    ids,
    *,
    gate=False,
    prepare=False,
    prefix=0,
    stop=0,
    source=False,
    drain=False,
    cancel=False,
    store=None,
    retirement=None,
    output=8,
):
    def digest(i):
        if store is None:
            return hashlib.sha256(array("I", prompts[i])).hexdigest()
        if source:
            return store.publish(ids[i], prompts[i])
        return store.digests[ids[i]]

    for j, port in enumerate(ports[cp]):
        hashes = {ids[i]: digest(i) for i in range(j, len(prompts), len(ports[cp]))}
        dump(
            work / f"run-{port}",
            dict(
                ids=hashes,
                label=label,
                prefix=prefix,
                cut=stop,
                gate=gate,
                prepare=prepare,
                source=source,
                drain=drain,
                cancel=cancel,
                retirement=retirement,
            ),
        )
    return [
        asyncio.create_task(
            infer(
                s,
                ports[cp][i % len(ports[cp])],
                tokens,
                ids[i],
                output,
                store.digests[ids[i]] if store is not None and not source else None,
            )
        )
        for i, tokens in enumerate(prompts)
    ]


def new_ids(count):
    key = f"fx{count:02d}" + uuid4().hex[:12]
    return [f"{key}{i:03d}" for i in range(count)]


async def all_ports(s, cp, path):
    return await asyncio.gather(*(api(s, p, path, {}) for p in ports[cp]))


async def reset(s, cp):
    for _ in range(300):
        if all(row["success"] for row in await all_ports(s, cp, "reset_prefix_cache")):
            return
        await asyncio.sleep(0.02)
    raise TimeoutError(cp)


async def reference(cp, tag):
    async with ClientSession(
        connector=TCPConnector(force_close=True),
        timeout=ClientTimeout(total=1200),
        read_bufsize=1 << 21,
    ) as s:
        data = await samples(s, cp)
        if tag.startswith("smoke"):
            data = [ids[:1024] for ids in data[:2]]
        ids = new_ids(len(data))
        with Events() as events:
            await reset(s, cp)
            tasks = enqueue(s, cp, tag, data, ids)
            rows = await asyncio.gather(*tasks)
            await events.wait(cp, tag, "done")
            assert all(len(r["tokens"]) == 8 for r in rows)
            print(tag, len(rows), flush=True)
            dump(
                node / f"{tag}.json",
                dict(
                    cp=cp, events=events.log, results=rows, lengths=list(map(len, data))
                ),
            )
            await reset(s, cp)


if __name__ == "__main__":
    asyncio.run(reference(int(sys.argv[1]), sys.argv[2]))
