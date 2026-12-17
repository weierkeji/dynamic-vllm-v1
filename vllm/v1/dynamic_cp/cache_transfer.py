# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind the real vLLM block IDs to an address plan at the drained boundary."""

import ctypes
import os
from time import monotonic

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed import get_pcp_group

from . import vm
from .cache_mapping import mapped, read
from .page_plan import Case, Geometry, replica

# One row per pair. Up to eight fragments, each with seven live blocks.
SRC, DST, PACK, UNPACK, WIDTH = 0, 56, 112, 120, 128


def tensors(values, dtype=torch.int32):
    x = torch.from_numpy(
        np.asarray(values, dtype=np.int32 if dtype == torch.int32 else np.int64)
    )
    return x.to(device="cuda", non_blocking=True)


def tiles(entries):
    out = []
    for a, b, left, right, size in entries:
        assert (left | right | size) % 16 == 0
        for i in range(0, size, 16384):
            out.append((a, b, left + i, right + i, min(16384, size - i)))
    return tensors(out)


def launch(w, plan, table, errors=None):
    code = w.move_kernel(
        plan.data_ptr(),
        len(plan),
        table.data_ptr(),
        len(table),
        table.stride(0),
        torch.cuda.current_stream().cuda_stream,
        0 if errors is None else errors.data_ptr(),
    )
    if code:
        raise RuntimeError(("cache move", code))


def setup(w, cp, r):
    if hasattr(w, "cache_bases"):
        return {}
    lib = ctypes.CDLL(str(vm.work / "move.so"))
    lib.move_rows.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    w.move_kernel = lib.move_rows
    w.geometry = Geometry(vm.work)
    w.cache_bases = {}
    for group in (4, 8):
        for rank in range(8) if cp == 8 else (r,):
            layout = read(f"layout-{group}-{rank}.json")
            base = layout["base"] if (group, rank) == (cp, r) else mapped(layout)
            w.cache_bases[group, rank] = base
    w.native_moves = {}
    return dict(mappings=len(w.cache_bases) - 1)


def address(blocks, p, r, i, slot, groups, w):
    stride = w.geometry.stride * (8 // p)
    j = slot if p == 8 else replica(groups, r)
    ids = blocks[2 * i + j]
    base = w.cache_bases[p, r]
    return [base + b * stride for b in ids]


def pieces(g, kind, f, t):
    old, new = g.stride * (1 + bool(f)), g.stride * (1 + bool(t))
    for a, b, n in g.transfer(kind, f, t):
        u, x = divmod(a, old)
        v, y = divmod(b, new)
        assert u == v and x + n <= old and y + n <= new
        yield u, x, y, n


class Native:
    def __init__(self, w, r, origin):
        reverse = origin == 4
        name = os.environ["AX_GROUPS"]
        self.case = case = Case(name, reverse, 1, 1)
        self.src = origin
        self.rank = r
        self.outgoing, self.incoming = [], []
        send = [0] * 8
        recv = [0] * 8
        pack, unpack, direct = [], [], []
        for k, part, s, d, _, _ in case.fragments(0):
            if r not in (s.rank, d.rank):
                continue
            route = (part, s.rank, d.rank, s.slot % 2, d.slot % 2)
            if s.rank == r:
                self.outgoing.append(
                    ((part if reverse else part // 2 * 2 + s.slot), *route[1:])
                )
            if d.rank == r:
                self.incoming.append(route)
            for j, x, y, n in pieces(w.geometry, k, s.fmt, d.fmt):
                a = 7 * part + j
                if s.rank == r:
                    pack.append(
                        (
                            7 * self.outgoing[-1][0] + j,
                            PACK + d.rank,
                            x,
                            send[d.rank],
                            n,
                        )
                    )
                    send[d.rank] += n
                if d.rank == r:
                    unpack.append((UNPACK + s.rank, DST + a, recv[s.rank], y, n))
                    direct.append((a, DST + a, x, y, n))
                    recv[s.rank] += n
        self.direct = tiles(direct)
        self.pack, self.unpack = tiles(pack), tiles(unpack)
        self.send, self.recv = send, recv

    def rows(self, w, old, new, routes):
        table = np.zeros((len(old) // 2, WIDTH), dtype=np.int64)
        for i, row in enumerate(table):
            for part, s, d, j, k in routes:
                x = part * 7
                row[x : x + 7] = address(old, self.src, s, i, j, self.case.groups, w)
                row[DST + x : DST + x + 7] = address(
                    new, 12 - self.src, d, i, k, self.case.groups, w
                )
        return table

    def transfer(self, w, old, new, mode):
        rows = self.rows(w, old, new, self.incoming)
        traffic = (sum(self.recv) - self.recv[self.rank]) * len(rows)
        data = dict(remote=traffic, payload=sum(self.recv) * len(rows), staging=0)
        if mode == "nccl":
            q = min(2, len(rows))
            assert len(rows) % q == 0
            out = self.rows(w, old, new, self.outgoing)
            buffers = []
            for table, first, sizes in [
                (out, PACK, self.send),
                (rows, UNPACK, self.recv),
            ]:
                buf = torch.empty(sum(sizes) * q, dtype=torch.uint8, device="cuda")
                buffers.append(buf)
                offset = buf.data_ptr()
                for j, n in enumerate(sizes):
                    table[:, first + j] = offset + np.arange(len(table)) % q * n
                    offset += q * n
            data["staging"] = sum(t.numel() for t in buffers)
            out, rows = tensors(out, torch.long), tensors(rows, torch.long)
            group = get_pcp_group().device_group
            data["before_move"] = monotonic()
            for i in range(0, len(rows), q):
                launch(w, self.pack, out[i : i + q])
                dist.all_to_all_single(
                    buffers[1],
                    buffers[0],
                    [v * q for v in self.recv],
                    [v * q for v in self.send],
                    group=group,
                )
                launch(w, self.unpack, rows[i : i + q])
        else:
            assert mode == "direct"
            rows = tensors(rows, torch.long)
            data["before_move"] = monotonic()
            launch(w, self.direct, rows)
        torch.accelerator.synchronize()
        data["moved"] = monotonic()
        w.compare_output = self.direct, rows
        return data


def handle(w, cp, r, op, **kw):
    if op == "open":
        return setup(w, cp, r)
    if op == "initialize":
        assert cp == 8
        for p in (4, 8):
            w.native_moves[p] = Native(w, r, p)
        torch.accelerator.synchronize()
        return dict(sizes=[v.recv for v in w.native_moves.values()])
    if op == "verify":
        errors = torch.zeros(1, device="cuda", dtype=torch.int64)
        launch(w, *w.compare_output, errors)
        return dict(errors=int(errors.item()))
    if op == "move" and kw["mode"] in ("nccl", "direct"):
        assert cp == 8
        req = read("movement.json")
        result = w.native_moves[req["source"]].transfer(
            w, req["old"], req["new"], kw["mode"]
        )
        return result
    from . import split_cache

    return split_cache.handle(w, cp, r, op, **kw)
