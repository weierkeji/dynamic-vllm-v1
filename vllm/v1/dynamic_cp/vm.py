# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes as c
import json
import os
import socket
import threading
from pathlib import Path

import torch

work = Path(os.environ["WORK"])
node = Path(os.environ["NODE"])
lib = c.CDLL(str(work / "native.so"))
U = c.c_ulonglong
tables = {}


def call(name, *args):
    args = [U(a) if isinstance(a, int) else a for a in args]
    rc = getattr(lib, name)(*args)
    if rc:
        raise RuntimeError((name, rc, repr(args)[:240]))


def get(name, *args):
    out = U()
    call(name, *args, c.byref(out))
    return out.value


def parts(rows):
    return (U * (len(rows) * 5))(
        *(v for row in rows for v in (*row, *([0] * (5 - len(row)))))
    )


def make(rows):
    return get("prepare", parts(rows), len(rows))


def handleshare(r, key, handles):
    values = [get("exportfd", h) for h in handles]
    path = str(work / f"sock{r}-{key}")
    Path(path).unlink(missing_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(8)

    def send():
        while True:
            conn, _ = srv.accept()
            with conn:
                for j in range(0, len(values), 128):
                    socket.send_fds(conn, [b"f"], values[j : j + 128])

    t = threading.Thread(target=send, daemon=True)
    t.start()
    tables[key] = (values, t)


def imported(r, key, count):
    path = str(work / f"sock{r}-{key}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(80)
        s.connect(path)
        fds = []
        while len(fds) < count:
            data, v, _, _ = socket.recv_fds(s, 1, 128)
            if not data:
                break
            fds += v
    assert len(fds) == count, (key, count, len(fds))
    try:
        return [get("fromfd", fd) for fd in fds]
    finally:
        for fd in fds:
            os.close(fd)


def info(cp, r):
    return json.loads((work / f"i{cp}-{r}.json").read_text())


def big(i):
    return {
        k: v
        for k, v in i["params"].items()
        if k.endswith((".w13_weight", ".w2_weight")) and v[1] >= 288 * 2**20
    }


def logical(i):
    direct = big(i)
    assert len(direct) == 86, len(direct)
    byaddr = {v[0]: name for name, v in direct.items()}
    result = []
    for p, n in i["ranges"]:
        name = byaddr.get(p)
        if name:
            assert direct[name][1] == n, (p, n, name)
        result.append((p, n // 2 if name else n, name))
    assert sum(bool(row[2]) for row in result) == 86
    return result


def install(d, p, sizes, device):
    from vllm.device_allocator import cumem

    assert (
        sum(sizes) == d.handle[1]
        and p == d.handle[2]
        and all(n % (2 << 20) == 0 and n > 0 for n in sizes)
    )
    torch.cuda.synchronize()
    cumem.unmap_and_release(d.handle)
    hs = []
    for n in sizes:
        h = get("create", n, device)
        call("assign", p, n, h, device)
        hs.append(h)
        p += n
    U.from_address(d.handle[3]).value = hs[0]
    return hs
