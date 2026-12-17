# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run a real switch between the PCP8 engine and two co-located PCP4 engines."""

import asyncio
import os
import sys
from time import monotonic as clock

from aiohttp import ClientSession, ClientTimeout, TCPConnector
from client_online import (
    Events,
    all_ports,
    cut,
    dump,
    enqueue,
    new_ids,
    node,
    ports,
    reset,
    rpc,
    samples,
)
from telemetry import Meters

from vllm.v1.dynamic_cp.policies import STAGES


async def safe(cp):
    rows = await rpc(cp, "fence")
    assert all(r["tx"] == r["rx"] == 0 for r in rows)
    return rows


async def run(s, data, events, meters, source, stage, prompts):
    target = 12 - source
    mode, method, move, background = STAGES[stage]
    drain = True
    ids = new_ids(len(prompts))
    target_ids = new_ids(len(prompts))
    marks = data["marks"] = {}
    counters = data["links"] = {}
    data.update(
        stage=stage,
        source=source,
        target=target,
        weights=method,
        mode=mode,
        move=move,
        ids=ids,
        target_ids=target_ids,
        lengths=list(map(len, prompts)),
        placement=os.environ["AX_GROUPS"],
    )
    assert data["placement"] == "even"

    def mark(name, read=False):
        marks[name] = clock()
        if read:
            counters[name] = meters.links()
        print(name, round(marks[name], 5), flush=True)

    await reset(s, source)
    await reset(s, target)
    await all_ports(s, source, "resume")
    mark("load")
    old = enqueue(s, source, "src", prompts, ids, stop=cut, source=True, drain=drain)
    await events.wait(source, "src", "step")
    armed = asyncio.create_task(events.wait(source, "src", "armed"))
    finished, _ = await asyncio.wait([armed, *old], return_when=asyncio.FIRST_COMPLETED)
    if armed not in finished:
        armed.cancel()
        next(iter(finished)).result()
        raise RuntimeError("Source completed without reaching the cut")
    await armed
    counters["start"] = meters.links()
    mark("start")
    events.release(source)
    data["drained"] = await asyncio.gather(*old)
    await events.wait(source, "src", "done")
    await reset(s, source)
    mark("drain")
    data["safety"] = await safe(source)
    mark("safe", True)
    if source == 8:
        data["binding"] = await rpc(4, "online_bind", mode=method)
    mark("bound")
    data["weight_ops"] = await rpc(target, "cpu")
    if source == 4:
        data["detach"] = await rpc(4, "unbind")
    mark("weights", True)
    tasks = enqueue(
        s,
        target,
        "dst",
        prompts,
        target_ids,
        gate=True,
        prefix=cut if move else 0,
        stop=0,
    )
    await events.wait(target, "dst", "admit")
    mark("admitted")
    mark("cache", True)
    mark("retired")
    data["memory_pre_resume"] = meters.sample()
    counters["finish"] = meters.links()
    mark("publish")
    await all_ports(s, target, "resume")
    mark("resumed")
    first = await events.wait(target, "dst", "first")
    start = {k: v for e in first for k, v in e["start"].items()}
    assert start == {rid: cut if move else 0 for rid in target_ids}
    mark("first")
    await events.wait(target, "dst", "step")
    mark("step")
    data["results"] = await asyncio.gather(*tasks)
    await events.wait(target, "dst", "done")
    mark("generated")
    assert all(
        row["count"] == n and row["reason"] == "length" and len(row["tokens"]) == 8
        for row, n in zip(data["results"], data["lengths"], strict=True)
    )
    await safe(target)
    await reset(s, target)
    if os.environ.get("CHECK_WEIGHTS"):
        data["check"] = await rpc(target, "check")
        assert all(t["mismatch"] == 0 for t in data["check"])


async def main(label, source, actions):
    if not label.replace("_", "").isalnum() or source not in (4, 8):
        raise ValueError("Invalid experiment label or source")
    async with ClientSession(
        connector=TCPConnector(force_close=True),
        timeout=ClientTimeout(total=1200),
        read_bufsize=1 << 21,
    ) as session:
        question = label.startswith("needle")
        if question:
            from memory_question import assemble, verify

            prompts = await assemble(session, ports[source][0])
        else:
            prompts = await samples(session, source)
        for stage in actions:
            for _ in range(1 if os.environ.get("ONE_WAY") else 2):
                name = f"{label}-{stage}-{source}"
                path = node / f"{name}.json"
                assert not path.exists(), path
                data = {}
                print("START", name, flush=True)
                with Events() as events, Meters() as meters:
                    try:
                        await run(session, data, events, meters, source, stage, prompts)
                        if question:
                            data["retrieval"] = verify(data["results"])
                            assert all(data["retrieval"]["correct"]), data["retrieval"]
                    finally:
                        data["events"] = events.log
                        times = data.get("marks", {})
                        begin = times.get("start", 0) - 0.05
                        end = times.get("step", clock())
                        data["memory"] = [
                            (t, v) for t, v in meters.samples if begin <= t <= end
                        ]
                        dump(path.with_suffix(".partial"), data)
                path.with_suffix(".partial").replace(path)
                source = 12 - source


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:]))))
