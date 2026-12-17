# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
import json
import os
import time
from pathlib import Path

import torch

from vllm.device_allocator import cumem
from vllm.distributed.parallel_state import get_dcp_group, get_ep_group, get_pcp_group

node = Path(os.environ["NODE"])
work = Path(os.environ["WORK"])
clock = time.monotonic
Gi = 1 << 30


def ids():
    cp = int(os.environ["LAYOUT"])
    rank = get_pcp_group().rank_in_group
    from .layout import physical

    return cp, physical(cp, rank)


def storage():
    return cumem.CuMemAllocator.get_instance().pointer_to_data


def weights():
    return sorted(
        (ptr, d.handle[1]) for ptr, d in storage().items() if d.tag == "weights"
    )


def snapshot(w):
    cp, gpu = ids()
    torch.cuda.synchronize()
    ranges = weights()
    runner = w.model_runner
    models = [("t", runner.model), ("m", runner.speculator.model)]
    params = {}
    buffers = {}
    for kind, model in models:
        for group, pairs in (
            (params, model.named_parameters()),
            (buffers, model.named_buffers()),
        ):
            for nm, t in pairs:
                if t.device.type != "cuda" or not t.numel():
                    continue
                group[kind + "." + nm] = [
                    t.data_ptr(),
                    t.numel() * t.element_size(),
                    list(t.shape),
                    str(t.dtype),
                    list(t.stride()),
                    t.is_contiguous(),
                ]
    blocks = []
    ptrs = dict(ranges)
    for seg in torch.cuda.memory_snapshot():
        if seg["address"] in ptrs:
            blocks.extend(
                (b["address"], b["requested_size"])
                for b in seg["blocks"]
                if b["state"] == "active_allocated"
            )
    info = dict(
        pid=os.getpid(),
        gpu=gpu,
        cp=cp,
        device=torch.cuda.current_device(),
        ranges=ranges,
        params=params,
        buffers=buffers,
        blocks=blocks,
        groups=[
            (g.world_size, g.rank_in_group, id(g.device_group))
            for g in (get_pcp_group(), get_dcp_group(), get_ep_group())
        ],
        kv=[(p, d.handle[1]) for p, d in storage().items() if d.tag == "kv_cache"],
    )
    path = node / f"i{cp}-{gpu}.json"
    path.write_text(json.dumps(info))
    (work / path.name).write_text(json.dumps(info))
    w.ax_info = info
    return dict(
        pid=os.getpid(),
        gpu=gpu,
        cp=cp,
        bytes=sum(ptrs.values()),
        n=len(ranges),
        parameters=len(params),
        blocks=len(blocks),
        kv=info["kv"],
        free=torch.cuda.mem_get_info()[0],
    )


def shadow(w):
    from .host_image import region

    cp, r = ids()
    sizes = weights()
    total = sum(n for p, n in sizes)
    start = clock()
    if not getattr(w, "ax_info", None):
        snapshot(w)
    mask = set(os.sched_getaffinity(0))
    try:
        cores = {r // 4 * 48 + 2 + (r % 4) * 4}
        if mask >= cores:
            os.sched_setaffinity(0, cores)
        if not getattr(w, "ax_saved", False):
            host = region(w, "_ax_host", total)
            pinned = clock()
            idx = 0
            for p, n in sizes:
                host.copy(idx, p, n, True)
                idx += n
            w.ax_saved = True
        else:
            pinned = start
    finally:
        os.sched_setaffinity(0, mask)
    return dict(cp=cp, r=r, bytes=total, pin=pinned - start, backup=clock() - pinned)


def action(w, op, **kw):
    cp, r = ids()
    if op.startswith("online_"):
        from . import weights

        return importlib.reload(weights).run(w, cp, r, op[7:], **kw)
    if op == "snapshot":
        return snapshot(w)
    if op == "shadow":
        return shadow(w)
    if op == "park":
        assert cp == 4 and w.ax_saved
        torch.cuda.synchronize()
        cumem.CuMemAllocator.get_instance().discard("weights")
        torch.cuda.empty_cache()
        return dict(r=r, free=torch.cuda.mem_get_info()[0])
    if op in ("capture", "steps"):
        from . import observe

        return observe.action(w, op, cp, r)
    from . import weight_storage

    return importlib.reload(weight_storage).dispatch(w, op, cp, r, kw)
