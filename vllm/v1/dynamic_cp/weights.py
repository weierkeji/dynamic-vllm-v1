# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online weight movement, activated through the existing SwitchProbe RPC."""

import importlib
import os
from time import monotonic

import torch

from . import vm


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


def bind(w, r, mode):
    if not hasattr(w, "online_bindings"):
        cols = sorted(vm.big(w.ax_info))
        own = dict(zip(cols, vm.imported(r, "own", len(cols))))
        layout = vm.logical(w.ax_info)
        new = vm.imported(r, "kv", len(layout))
        rows = []
        for (p, n, k), h in zip(layout, new, strict=True):
            if k:
                local = r % 2
                rows.append((p + local * n, n, own[k]))
                p += (1 - local) * n
            rows.append((p, n, h))
        w.online_bindings = rows
    assert not getattr(w, "ax_bound", False)
    device = torch.accelerator.current_device_index()
    w.ax_bindings = [(*row, device) for row in w.online_bindings]
    for row in w.ax_bindings:
        vm.call("assign", *row)
    w.ax_bound = True
    return dict(mappings=len(w.ax_bindings))


def run(w, cp, r, op, **kw):
    start = monotonic()
    data = {}
    if op == "free":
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
    elif op == "bind":
        assert cp == 4
        data = bind(w, r, **kw)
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
