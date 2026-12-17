# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
import os
from time import monotonic as tick

import torch

from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group

from . import vm, weight_regions, worker_ops


def images(w):
    if hasattr(w, "ax_upload"):
        return
    w.ax_offsets = {}
    rows = []
    pos = 0
    for p, n in w.ax_info["ranges"]:
        w.ax_offsets[p] = pos
        for j in range(0, n, 512 << 20):
            left = p + j
            end = p + min(n, j + (512 << 20))
            while left < end:
                off = pos + left - p
                size = min(end - left, (512 << 20) - off % (512 << 20))
                rows.append((w._ax_host.ptr + off, left, size))
                left += size
        pos += n
    w.ax_upload = (vm.parts(rows), len(rows))
    covered = []
    seen = set()
    misses = []
    pts = sorted(w.ax_offsets)
    for name, (p, n, *_) in weight_regions.weights(w.ax_info).items():
        if (p, n) in seen:
            continue
        seen.add((p, n))
        idx = bisect.bisect_right(pts, p) - 1
        if idx < 0 or p + n > pts[idx] + w.ax_info["ranges"][idx][1]:
            misses.append(name)
            continue
        covered.append((p, w._ax_host.ptr + w.ax_offsets[pts[idx]] + p - pts[idx], n))
    assert not misses, misses[:12]
    w.ax_check = vm.make(covered)
    w.ax_bytes = sum(n for p, h, n in covered)
    print("AX image", len(rows), pos, w.ax_bytes, len(covered), flush=True)


def metadata(w):
    images(w)
    if hasattr(w, "ax_meta"):
        return
    i = w.ax_info
    spans = sorted(set((v[0], v[0] + v[1]) for v in i["params"].values()))
    assert len(i["blocks"]) > 100
    remain = []
    for p, n in sorted(i["blocks"]):
        a, b = p, p + n
        for length, h in spans:
            if h <= a:
                continue
            if length >= b:
                break
            if length > a:
                remain.append((a, length - a))
            a = max(a, h)
        if a < b:
            remain.append((a, b - a))
    size = sum((n + 255) // 256 * 256 for p, n in remain)
    assert size < 4 << 30, size
    w.ax_meta = torch.empty(max(size, 256), device="cuda", dtype=torch.uint8)
    rows = []
    pos = 0
    for p, n in remain:
        rows.append((p, w.ax_meta.data_ptr() + pos, n))
        pos += (n + 255) // 256 * 256
    if rows:
        vm.call("run", vm.make(rows))
        w.ax_fix = vm.make([(q, p, n) for p, q, n in rows])
    w.ax_msize = size
    print("AX meta", len(remain), size, flush=True)


def rehome(w, r):
    images(w)
    if getattr(w, "ax_home", False):
        return
    data = worker_ops.storage()
    names = vm.big(w.ax_info)
    handles = []
    for name in sorted(names):
        p, n = names[name][:2]
        assert p in data and n == data[p].handle[1], name
        handles.extend(vm.install(data[p], p, [n], torch.cuda.current_device()))
    vm.handleshare(r, "own", handles)
    vm.call("upload", *w.ax_upload)
    w.ax_home = True


def slotmap(info, base):
    segs = vm.logical(info)
    offsets = {}
    pos = 0
    points = []
    for addr, n, key in segs:
        offsets[addr] = base + pos
        points.append(addr)
        pos += n

    def lookup(p, n):
        j = bisect.bisect_right(points, p) - 1
        a, length, k = segs[j]
        assert j >= 0 and (p + n <= a + length or (p == a and k)), (p, n, a, length, k)
        return offsets[a] + p - a

    return lookup, pos


def dispatch(w, op, cp, r, kw):
    t = tick()
    ans = {}
    if op == "metadata":
        metadata(w)
        ans["meta"] = w.ax_msize
    elif op == "canonical":
        del w.ax_upload
        images(w)
        ans["checked"] = w.ax_bytes
    elif op == "home":
        assert cp == 8 and w.ax_saved
        rehome(w, r)
    elif op == "unbind":
        assert cp == 4 and w.ax_bound
        torch.cuda.synchronize()
        for addr, n, h, d in w.ax_bindings:
            vm.call("detach", addr, n)
        w.ax_bound = False
    elif op == "cpu":
        assert cp == 8 or w.ax_bound
        vm.call("upload", *w.ax_upload)
    elif op == "fix":
        assert cp == 4 and w.ax_bound
        if getattr(w, "ax_fix", None):
            vm.call("run", w.ax_fix)
    elif op == "check":
        assert cp == 8 or w.ax_bound
        images(w)
        ans["mismatch"] = vm.get("verify", w.ax_check)
        ans["checked"] = w.ax_bytes
    elif op == "fence":
        link = get_kv_transfer_group().sub_connectors[0].connector_worker
        ans.update(tx=len(link._reqs_to_send), rx=len(link._recving_transfers))
        torch.cuda.synchronize()
    else:
        raise ValueError(op)
    return dict(
        ans,
        physical=r,
        seconds=tick() - t,
        pid=os.getpid(),
        free=torch.cuda.mem_get_info()[0],
    )
