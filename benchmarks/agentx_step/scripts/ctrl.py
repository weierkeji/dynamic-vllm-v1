# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ports = {4: [18140, 18141], 8: [18180]}
node = Path(os.environ["NODE"])


def request(port, uri, body=None, timeout=900):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/" + uri,
        headers={"Content-Type": "application/json"},
        data=json.dumps(body).encode() if body is not None else None,
    )
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=timeout
        ) as f:
            return f.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"control HTTP {e.code}") from e


def rpc(cp, op, **kwargs):
    def one(p):
        return json.loads(
            request(
                p,
                "collective_rpc",
                dict(method="switch_op", args=[op], kwargs=kwargs, timeout=800),
            )
        )["results"]

    with ThreadPoolExecutor(2) as pool:
        result = sum(pool.map(one, ports[cp]), [])
    assert len(result) == 8 and not any("error" in i for i in result), [
        i for i in result if "error" in i
    ][:1]
    return result


def wait(cp):
    for j in range(960):
        try:
            for p in ports[cp]:
                request(p, "health", timeout=4)
            return
        except Exception:
            time.sleep(2)
    raise TimeoutError(cp)


if __name__ == "__main__":
    cp = int(sys.argv[1])
    for op in sys.argv[2:]:
        print(time.time(), cp, op, flush=True)
        if op == "wait":
            wait(cp)
        else:
            res = rpc(cp, op)
            print(time.time(), op, json.dumps(res))
            assert len(res) == 8
