# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A source block stays alive through the last remote read and split use."""

import ctypes
import os
import socket
import threading
from time import monotonic

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed import get_pcp_group

from . import vm
from .cache_mapping import read
from .cache_transfer import DST, WIDTH, launch, pieces, tensors, tiles
from .page_plan import MIXED, Case, replica


def share_once(r, handle):
    path = vm.work / f"sock{r}-flight"
    path.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(1)
    server.settimeout(180)
    fd = vm.get("exportfd", handle)

    def send():
        try:
            conn, _ = server.accept()
            with conn:
                socket.send_fds(conn, [b"s"], [fd])
        finally:
            os.close(fd)
            server.close()
            path.unlink(missing_ok=True)

    threading.Thread(target=send, daemon=True).start()


def open_spare(w, r, case, create):
    granule = 2 << 20
    size = (case.extra * w.geometry.slot + granule - 1) // granule * granule
    assert not hasattr(w, "spare")
    device = torch.accelerator.current_device_index()
    if create:
        handle = vm.get("create", size, device)
        if not case.reverse:
            share_once(r, handle)
    else:
        (handle,) = vm.imported(r, "flight", 1)
    base = vm.get("reserve", size)
    vm.call("assign", base, size, handle, device)
    vm.call("giveup", handle)
    w.spare = (base, size)


def close_spare(w):
    torch.accelerator.synchronize()
    base, n = w.spare
    vm.call("detach", base, n)
    lib = ctypes.CDLL(str(vm.work / "read.so"))
    assert lib.free_va(vm.U(base), vm.U(n)) == 0
    del w.spare
    return dict(released=n)


class Placement:
    def __init__(self, w, rank, mode):
        self.w = w
        self.rank = rank
        data = read("movement.json")
        self.old = data["old"]
        self.new = data["new"]
        self.source = data["source"]
        self.prefix = data.get("prefix", 27648)
        self.target = 12 - self.source
        n = len(self.old) // 2
        self.case = Case(mode, self.source == 4, n, n if mode == "view" else 1)
        self.g = w.geometry
        self.routes = [[] for _ in range(n)]
        for i in range(n):
            for k, part, src, dst, _, s in self.case.fragments(i):
                if dst.rank == rank:
                    self.routes[i].append((k, part, src, dst, s))

    def addresses(self, view):
        if view.slot >= len(self.old):
            offset = (view.slot - len(self.old)) * self.g.slot
            assert view.rank == self.rank
            assert offset + self.g.slot <= self.w.spare[1]
            ptr = self.w.spare[0] + offset
            return [ptr + i * self.g.stride for i in range(7)]
        idx = view.slot
        if self.source == 4:
            assert not idx % 2
            idx += replica(MIXED, view.rank)
        ptr = self.w.cache_bases[self.source, view.rank]
        return [ptr + b * self.g.stride * (8 // self.source) for b in self.old[idx]]

    def move(self):
        w = self.w
        case = self.case
        open_spare(w, self.rank, case, True)
        rows = np.zeros((case.pairs, WIDTH), dtype=np.int64)
        total = 0
        plans = {}
        waves = []
        for i, routes in enumerate(self.routes):
            entries = []
            for k, part, src, dst, _ in routes:
                q = 7 * part
                rows[i, q : q + 7] = self.addresses(src)
                rows[i, DST + q : DST + q + 7] = self.addresses(dst)
                if src != dst:
                    assert src.rank != dst.rank
                    entries.append((k, part, src.fmt, dst.fmt))
            key = tuple(entries)
            if key not in plans:
                moves = []
                for k, part, a, b in entries:
                    for j, x, y, n in pieces(self.g, k, a, b):
                        u = 7 * part + j
                        moves.append((u, DST + u, x, y, n))
                plans[key] = tiles(moves), sum(row[-1] for row in moves)
            plan, remote = plans[key]
            total += remote
            if i % case.window == 0:
                waves.append(plan)
        device = tensors(rows, torch.long)
        group = get_pcp_group().device_group
        before = monotonic()
        for j, plan in enumerate(waves):
            if j:
                # NCCL orders every overwrite after all readers of that wave.
                dist.barrier(group=group)
            i = j * case.window
            launch(w, plan, device[i : i + case.window])
        torch.accelerator.synchronize()
        native = w.native_moves[self.source]
        expected = (sum(native.recv) - native.recv[self.rank]) * case.pairs
        assert total == expected
        return dict(
            before_move=before,
            moved=monotonic(),
            remote=total,
            payload=sum(native.recv) * case.pairs,
            staging=w.spare[1],
            waves=len(waves),
            recycled=case.pairs - case.window,
        )

    def publish(self, checked):
        from .split_ops import Readers

        w = self.w
        if self.target == 4:
            open_spare(w, self.rank, self.case, False)
        p = next(x for x in self.g.pages[self.target].values() if x.kind == "mla")
        stripe_count = p.rows // p.stripe
        lane = (
            self.rank
            if self.target == 8
            else MIXED[replica(MIXED, self.rank)].index(self.rank)
        )
        # Only completed stripes may be read through the old view. The
        # continuation writes the rest of the last block in native storage.
        assert self.prefix % 64 == 0
        valid = len(range(lane, self.prefix // 64, self.target))
        stripes = np.zeros((p.blocks, stripe_count, 2), dtype=np.int64)
        rows = np.zeros((self.case.pairs, WIDTH), dtype=np.int64)
        plans = {}
        count = 0
        for i, routes in enumerate(self.routes):
            selector = []
            for k, part, _, dst, slot in routes:
                q = 7 * part
                ptrs = self.addresses(dst)
                target = self.new[2 * i + slot]
                dest_fmt = 0 if self.case.reverse else part % 2 + 1
                base = w.cache_bases[self.target, self.rank]
                rows[i, q : q + 7] = ptrs
                rows[i, DST + q : DST + q + 7] = [base + v * p.stride for v in target]
                selector.append((k, part, dst.fmt, dest_fmt))
                if k == "mla":
                    for j in (3, 4, 5):
                        for t in range(18):
                            off = t if not dest_fmt else 2 * t + dest_fmt - 1
                            if (j - 3) * stripe_count + off >= valid:
                                continue
                            index = t if not dst.fmt else 2 * t + dst.fmt - 1
                            cp = 4 if dst.fmt else 8
                            view = stripes[target[j], off]
                            assert view[0] == 0
                            view[:] = ptrs[j], (cp << 32) + index
                            count += 1
            key = tuple(selector)
            plans.setdefault(key, []).append(i)
        assert count == len(self.old) * valid // (8 // self.target)
        state = []
        failures = torch.zeros(1, device="cuda", dtype=torch.int64)
        for key, indices in plans.items():
            copies, baseline = [], []
            for k, part, a, b in key:
                for j, x, y, n in pieces(self.g, k, a, b):
                    index = 7 * part + j
                    item = (index, DST + index, x, y, n)
                    if checked:
                        baseline.append(item)
                    if k in ("kda", "tail"):
                        copies.append(item)
            batch = tensors(rows[indices], torch.long)
            if checked:
                launch(w, tiles(baseline), batch, failures)
            state.append((tiles(copies), batch))
        if checked:
            assert int(failures.item()) == 0, "invalid published view"
        w.readers = Readers(
            w, self.target, tensors(stripes, torch.long), state, checked
        )
        w.readers.install()
        torch.accelerator.synchronize()
        return dict(
            stripes=count, checked=checked, staging=w.spare[1], table=stripes.nbytes
        )


def handle(w, cp, r, op, **kw):
    if op == "move":
        assert cp == 8
        return Placement(w, r, kw["mode"]).move()
    if op == "publish":
        p = Placement(w, r, kw["mode"])
        assert cp == p.target
        return p.publish(kw["checked"])
    if op == "close":
        result = w.readers.close()
        del w.readers
        return dict(result, **close_spare(w))
    if op == "release":
        return close_spare(w)
    raise ValueError(op)
