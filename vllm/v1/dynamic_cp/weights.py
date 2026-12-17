# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online weight movement, activated through the existing SwitchProbe RPC."""

import importlib
import os
from time import monotonic

import torch
import torch.distributed as dist

from vllm.distributed import get_pcp_group

from . import vm, weight_regions, weight_storage
from .layout import MIXED


def buckets(r):
    group = next(row for row in MIXED if r in row)
    return [v // 2 for v in group]


@torch.inference_mode()
def permute(w, r):
    order = buckets(r)
    if order == list(range(4)):
        return {}
    pg = get_pcp_group().device_group
    me = dist.get_rank(pg)
    assert order[me] == r // 2
    dist.barrier(group=pg)
    perm = torch.tensor(order, device="cuda")
    count = 0
    for model in (w.model_runner.model, w.model_runner.speculator.model):
        for name, t in model.named_parameters():
            if ".mlp.gate." in name:
                assert t.shape[0] == 288
                rows = t.view(4, -1)
                rows.copy_(rows.index_select(0, perm))
                count += 1
            if ".mlp.experts.routed_experts." in name:
                assert t.shape[0] == 72 and t.is_contiguous()
                if order[me] != me:
                    data = t.view(torch.uint8)
                    scratch = torch.empty_like(data)
                    handles = dist.batch_isend_irecv(
                        [
                            dist.P2POp(dist.isend, data, order.index(me), pg),
                            dist.P2POp(dist.irecv, scratch, order[me], pg),
                        ]
                    )
                    for h in handles:
                        h.wait()
                    data.copy_(scratch)
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    assert count == 86, count
    return dict(order=order, gates=count)


def pool(w, r):
    """Reserve blank physical pages only. Neither live KV pool is borrowed."""
    if not hasattr(w, "scratch"):
        layout = vm.logical(vm.info(4, r))
        total = sum(n for p, n, k in layout)
        device = torch.accelerator.current_device_index()
        free = torch.accelerator.get_memory_info()[0]
        if free <= total + (256 << 20):
            return dict(ready=False, total=total, before=free)
        addr = vm.get("reserve", total)
        handles = []
        cursor = addr
        for _, n, _ in layout:
            h = vm.get("create", n, device)
            vm.call("assign", cursor, n, h, device)
            cursor += n
            handles.append(h)
        vm.handleshare(r, "kv", handles)
        w.scratch = addr, total
    return dict(ready=True, byte_count=w.scratch[1])


def map_peer(r, sizes, name):
    ptr = start = vm.get("reserve", sum(sizes))
    addrs = []
    for n, h in zip(sizes, vm.imported(r, name, len(sizes)), strict=True):
        vm.call("assign", ptr, n, h, torch.accelerator.current_device_index())
        vm.call("giveup", h)
        addrs.append(ptr)
        ptr += n
    return start, addrs


def plan(w, r):
    if hasattr(w, "online_plans"):
        return w.plan_stats
    own = w.ax_info
    left, right = vm.info(4, r), vm.info(4, r ^ 1)
    local, _ = weight_storage.slotmap(left, w.scratch[0])
    start, _ = map_peer(r ^ 1, [n for _, n, _ in vm.logical(right)], "kv")
    remote, size = weight_storage.slotmap(right, start)
    ep = vm.big(own)
    _, old = map_peer(r ^ 1, [ep[k][1] for k in sorted(ep)], "own")
    old = dict(zip(sorted(ep), old))
    forward, back, shared, clone, restore, send, shuffle = ([] for _ in range(7))
    a4, b4 = weight_regions.weights(left), weight_regions.weights(right)
    seen = set()
    for key, (a, b, shape, dtype, *_) in weight_regions.weights(own).items():
        m, n, target, kind, *_ = a4[key]
        if (m, n) in seen:
            continue
        seen.add((m, n))
        assert dtype == kind and n == b4[key][1]
        x, y = local(m, n), remote(b4[key][0], n)
        if key in ep:
            assert n == 2 * b
            clone.append((a, x, b))
            restore.append((x, a, b))
            send.append((a, y, b))
            shuffle.append((x, old[key], b))
        elif b == n:
            if ".mlp.gate." in key:
                assert shape[0] == 288
                block = n // 4
                for j, rank in enumerate(buckets(r)):
                    shared.append((a + rank * block, x + j * block, block))
            else:
                shared.append((a, x, b))
        elif shape == [3336, 4096]:
            assert target == [6416, 4096]
            src = dst = 0
            for rows in [1024, 1024, 1024, 8]:
                amount = rows * 8192
                off = dst + (r % 2) * amount
                forward.extend((a + src, p + off, amount) for p in (x, y))
                back.append((x + off, a + src, amount))
                src += amount
                dst += amount * 2
            assert b - src == n - dst == 256 * 8192
            shared.append((a + src, x + dst, b - src))
            back.append((x + dst, a + src, b - src))
        else:
            assert n == 2 * b
            stride = 2048 if shape == [4096, 1024] else 0
            off = (r % 2) * (stride or b)
            forward.extend((a, p + off, b, stride) for p in (x, y))
            back.append((x + off, a, b, stride, 1))

    def volume(rows):
        return sum(t[2] for t in rows)

    w.online_plans = {
        "serial4": [vm.make(g) for g in (shuffle, shared, forward)],
        "serial8": [vm.make(g) for g in (restore, back)],
        "clone": vm.make(clone),
        "copy4": vm.make(shuffle + shared + forward),
        "copy8": vm.make(restore + back),
        "alias4": vm.make(send + shared + forward),
        "alias8": vm.make(back),
    }
    assert volume(clone) + volume(send + shared + forward) == sum(n for _, n in seen)
    w.plan_stats = dict(
        local_ep=volume(clone),
        forward=volume(send + shared + forward),
        backward=volume(back),
        remote=volume(send)
        + sum(t[2] for t in forward if start <= t[1] < start + size),
    )
    return w.plan_stats


def bind(w, r, mode):
    if not hasattr(w, "online_bindings"):
        cols = sorted(vm.big(w.ax_info))
        own = dict(zip(cols, vm.imported(r, "own", len(cols))))
        layout = vm.logical(w.ax_info)
        new = vm.imported(r, "kv", len(layout))
        w.online_bindings = {}
        for copy in (True, False):
            rows = []
            for (p, n, k), h in zip(layout, new, strict=True):
                if k:
                    local = (r % 2) ^ copy
                    rows.append((p + local * n, n, own[k]))
                    p += (1 - local) * n
                rows.append((p, n, h))
            w.online_bindings[copy] = rows
    assert not getattr(w, "ax_bound", False)
    device = torch.accelerator.current_device_index()
    w.ax_bindings = [
        (*row, device) for row in w.online_bindings[mode in ("serial", "copy")]
    ]
    for row in w.ax_bindings:
        vm.call("assign", *row)
    w.ax_bound = True
    return dict(mappings=len(w.ax_bindings))


def run(w, cp, r, op, **kw):
    start = monotonic()
    data = {}
    if op == "permute":
        assert cp == 4
        data = permute(w, r)
    elif op == "free":
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
    elif op == "ws":
        from vllm.v1.worker.workspace import current_workspace_manager

        manager = current_workspace_manager()
        assert len(manager._current_workspaces) == 1 and not manager.is_locked()
        before = manager._current_workspaces[0].numel()
        target = kw.get("size", before)
        if before > target:
            torch.accelerator.synchronize()
            manager._current_workspaces[0] = None
            torch.accelerator.empty_cache()
            manager._ensure_workspace_size(target)
        data = dict(size=manager._current_workspaces[0].numel(), before=before)
    elif op == "pool":
        assert cp == 8
        data = pool(w, r)
    elif op == "plan":
        assert cp == 8
        data = plan(w, r, **kw)
    elif op == "bind":
        assert cp == 4
        data = bind(w, r, **kw)
    elif op == "mapping_state":
        assert cp == 4
        active = w.ax_bindings if getattr(w, "ax_bound", False) else ()
        data = dict(mappings=len(active), mapped_bytes=sum(row[1] for row in active))
    elif op in ("copy4", "alias4", "copy8", "alias8", "serial4", "serial8"):
        assert cp == 8
        if op in ("copy4", "serial4"):
            vm.call("run", w.online_plans["clone"])
            dist.barrier(group=get_pcp_group().device_group)
        tasks = w.online_plans[op]
        for transfer in tasks if isinstance(tasks, list) else [tasks]:
            vm.call("run", transfer)
    else:
        from . import cache_transfer

        data = importlib.reload(cache_transfer).handle(w, cp, r, op, **kw)
    return dict(
        data,
        r=r,
        seconds=monotonic() - start,
        pid=os.getpid(),
        free=torch.accelerator.get_memory_info()[0],
    )
