# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run a real switch between the PCP8 engine and two co-located PCP4 engines."""

import asyncio
import json
import os
import sys
from time import monotonic as clock

from aiohttp import ClientSession, ClientTimeout, TCPConnector
from client_online import (
    Events,
    all_ports,
    api,
    cut,
    dump,
    enqueue,
    new_ids,
    node,
    ports,
    reset,
    rpc,
    samples,
    work,
)
from telemetry import Meters

from vllm.v1.dynamic_cp.handoff import LEASES, MODES, marker, transfer_ids
from vllm.v1.dynamic_cp.policies import STAGES
from vllm.v1.dynamic_cp.prompt_store import PromptStore


def ids_at(entries, ids, *, committed=cut):
    table = {k: v for entry in entries for k, v in entry["table"].items()}
    assert set(table) == set(ids)
    result = []
    for rid in ids:
        item = table[rid]
        assert item["committed"] == committed and item["pending"] == 0
        result.append(transfer_ids(item["groups"]))
    return result


async def safe(cp):
    rows = await rpc(cp, "fence")
    assert all(r["tx"] == r["rx"] == 0 for r in rows)
    return rows


async def change(target, method):
    if method == "cpu":
        return await rpc(target, "cpu")
    report = await rpc(8, "online_" + method + str(target))
    if target == 4:
        report += await rpc(4, "fix")
    return report


async def retire(s, cp, tasks, ids, data, events):
    async def abort(j, p):
        sel = ids[j :: len(ports[cp])]
        result = await api(
            s, p, "abort_requests", dict(request_ids=[f"cmpl-{key}-0" for key in sel])
        )
        assert result["aborted"] == len(sel)

    times = data["retirement"] = {"begin": clock()}
    await asyncio.gather(*(abort(j, port) for j, port in enumerate(ports[cp])))
    times["ack"] = clock()
    old = await asyncio.wait_for(asyncio.gather(*tasks), timeout=20)
    times["http"] = clock()
    assert all(row["reason"] == "abort" for row in old)
    data["retired"] = old
    if data["handoff"]:
        await events.wait(cp, "src", "detached")
    if data["handoff"] not in LEASES:
        await reset(s, cp)
    times["end"] = clock()


async def release_source(s, cp, ids, data):
    keys = ids[: len(ports[cp])]
    if data["handoff"] in LEASES:
        for key in keys:
            marker(key, "closed").touch(exist_ok=False)
        await reset(s, cp)
        data["returned"] = [
            json.loads(marker(key, "returned").read_bytes()) for key in keys
        ]
    data["source_ready"] = clock()
    data["destroyed"] = {}
    for key in keys:
        path = marker(key, "destroyed")
        if path.exists():
            data["destroyed"].update(json.loads(path.read_bytes()))


async def run(s, data, events, meters, source, stage, prompts, buffers, *, resident):
    target = 12 - source
    mode, method, move, background = STAGES[stage]
    drain, replay = mode == "request", stage == 1
    handoff = os.environ.get("HANDOFF")
    cancel = os.environ.get("CANCEL_STEP") == "1"
    if cancel and not (resident and stage == 9 and handoff == "async_lease"):
        raise ValueError("Cancellation requires the resident A4 baseline")
    audit = resident and os.environ.get("AUDIT_STEPS") == "1"
    progress = cut + 512 if resident else 0
    prefix = cut if move else 0
    if handoff is not None and (handoff not in MODES or stage != 9):
        raise ValueError("Select a supported HANDOFF mode with stage 9")
    store = buffers if handoff and handoff != "inline" else None
    prepare = bool(handoff) or os.environ.get("PREPARE_REQUESTS") == "1"
    if prepare and not move:
        raise ValueError("Preparing requests requires a migrated prefix")
    ids = new_ids(len(prompts))
    target_ids = new_ids(len(prompts)) if drain else ids
    marks = data["marks"] = {}
    counters = data["links"] = {}
    data.update(
        stage=stage,
        source=source,
        target=target,
        weights=method,
        mode=mode,
        move=move,
        prepare=prepare,
        handoff=handoff,
        resident=resident,
        cancel=cancel,
        progress=progress,
        ids=ids,
        target_ids=target_ids,
        lengths=list(map(len, prompts)),
        placement=os.environ["AX_GROUPS"],
    )
    assert (stage in (7, 8, 9)) == (data["placement"] == "mixed")

    def mark(name, read=False):
        marks[name] = clock()
        if read:
            counters[name] = meters.links()
        print(name, round(marks[name], 5), flush=True)

    def submit_target():
        mark("submit")
        return enqueue(
            s,
            target,
            "dst",
            prompts,
            target_ids,
            gate=True,
            prepare=prepare,
            store=store,
            prefix=cut if move else 0,
            stop=cut if replay else progress,
            cancel=cancel,
        )

    async def admission():
        received = await events.wait(target, "dst", "admit")
        if store is not None:
            store.close()
            data["unlinked"] = clock()
        return received

    await reset(s, source)
    await reset(s, target)
    if audit:
        await rpc(source, "capture")
    await all_ports(s, source, "resume")
    mark("load")
    old = enqueue(
        s,
        source,
        "src",
        prompts,
        ids,
        stop=cut,
        source=True,
        cancel=cancel,
        drain=drain,
        store=store,
        retirement=handoff,
    )
    data["shared_bytes"] = buffers.nbytes
    data["shared_write_ms"] = buffers.write_seconds * 1000
    await events.wait(source, "src", "step")
    if background and source == 8 and not resident:
        mark("background")
        data["binding"] = await rpc(4, "online_bind", mode=method)
        mark("prepared")
    tasks = submit_target() if prepare else None
    ready = asyncio.create_task(admission()) if handoff else None
    armed = asyncio.create_task(events.wait(source, "src", "armed"))
    finished, _ = await asyncio.wait(
        [armed, *old, *(tasks or [])], return_when=asyncio.FIRST_COMPLETED
    )
    if armed not in finished:
        armed.cancel()
        if ready is not None:
            ready.cancel()
        next(iter(finished)).result()
        raise RuntimeError("Request completed before reaching the cut")
    candidates = await armed
    if cancel:
        (prefix,) = {e["resume"] for e in candidates}
        assert 0 < cut - prefix <= 512 and prefix % 64 == 0
        assert sum(e["proposed"] for e in candidates) == (cut - prefix) * len(ids)
    data["prefix"] = prefix
    counters["start"] = meters.links()
    mark("start")
    events.release(source, cancel=cancel)
    if drain:
        data["drained"] = await asyncio.gather(*old)
        await events.wait(source, "src", "done")
        await reset(s, source)
    else:
        rows = await events.wait(source, "src", "cut")
        src = ids_at(rows, ids, committed=prefix if move else cut)
        assert not any(t.done() for t in old)
    mark("drain")
    data["safety"] = await safe(source)
    mark("safe", True)
    if source == 8 and not background:
        data["binding"] = await rpc(4, "online_bind", mode=method)
    mark("bound")
    data["weight_ops"] = await change(target, method)
    if source == 4 and not resident:
        data["detach"] = await rpc(4, "unbind")
    mark("weights", True)
    if tasks is None:
        tasks = submit_target()
    received = await (ready if ready is not None else admission())
    assert not any(t.done() for t in tasks)
    mark("admitted")
    if move:
        dst = ids_at(received, ids, committed=0 if prepare else cut)
        dump(
            work / "movement.json", dict(source=source, old=src, new=dst, prefix=prefix)
        )
        checked = bool(os.environ.get("CHECK_BYTES"))
        if stage in (8, 9) and checked:
            data["oracle"] = await rpc(8, "online_move", mode="direct")
        data["cache"] = await rpc(8, "online_move", mode=move)
        if stage in (8, 9):
            data["views"] = await rpc(
                target, "online_publish", mode=move, checked=checked
            )
    if os.environ.get("CHECK_BYTES") and move in ("nccl", "direct"):
        data["bytes"] = await rpc(8, "online_verify")
        assert all(t["errors"] == 0 for t in data["bytes"])
    mark("cache", True)
    if not drain and handoff != "async_lease":
        await retire(s, source, old, ids, data, events)
    mark("retire_gate" if handoff else "retired")
    data["memory_pre_resume"] = meters.sample()
    counters["finish"] = meters.links()
    mark("publish")
    await all_ports(s, target, "resume")
    mark("resumed")
    cleanup = None
    if handoff == "async_lease":
        cleanup = asyncio.create_task(retire(s, source, old, ids, data, events))
    if prepare:
        activated = await events.wait(target, "dst", "activated")
        assert all(
            e["prefix"] == prefix and e["begin"] >= marks["publish"] for e in activated
        )
    first = await events.wait(target, "dst", "first")
    start = {k: v for e in first for k, v in e["start"].items()}
    assert start == {rid: prefix for rid in target_ids}
    mark("first")
    await events.wait(target, "dst", "step")
    mark("step")
    if handoff in LEASES and os.environ.get("CHECK_BYTES"):
        if cleanup is not None:
            await cleanup
        data["early_reset"] = await all_ports(s, source, "reset_prefix_cache")
        assert not any(row["success"] for row in data["early_reset"])
    if progress:
        reached = await events.wait(target, "dst", "caught_up")
        marks["progress"] = max(e["now"] for e in reached)
    if replay:
        await events.wait(target, "dst", "caught_up")
        mark("caught_up", True)
    data["results"] = await asyncio.gather(*tasks)
    await events.wait(target, "dst", "done")
    mark("generated")
    assert all(
        row["count"] == n and row["reason"] == "length" and len(row["tokens"]) == 8
        for row, n in zip(data["results"], data["lengths"], strict=True)
    )
    await safe(target)
    if stage in (8, 9):
        data["consumed"] = await rpc(target, "online_close")
        if target == 4:
            data["release"] = await rpc(8, "online_release")
        for item in data["consumed"]:
            assert item["calls"]["advance"] == 1
            assert item["seen"] == 24, item
            assert not any(item["errors"]), item
    if handoff:
        mark("readers_closed")
        if cleanup is not None:
            await cleanup
        await release_source(s, source, ids, data)
    await reset(s, target)
    if audit:
        rows = await rpc(source, "steps")
        data["executed"] = rows
        assert len(rows) == 8
        for row in rows:
            assert sum(x[2] for x in row["counts"]) == prefix * len(ids) // len(
                ports[source]
            )
    if os.environ.get("CHECK_WEIGHTS"):
        data["check"] = await rpc(target, "check")
        assert all(t["mismatch"] == 0 for t in data["check"])


async def main(label, source, actions, *, resident=False):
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

            prompts = await assemble(
                session, ports[source][0], at_cut=label.startswith("needlecut")
            )
        else:
            prompts = await samples(session, source)
        for stage in actions:
            for _ in range(1 if os.environ.get("ONE_WAY") else 2):
                name = f"{label}-{stage}-{source}"
                path = node / f"{name}.json"
                assert not path.exists(), path
                data = {}
                print("START", name, flush=True)
                with Events() as events, Meters() as meters, PromptStore() as buffers:
                    try:
                        await run(
                            session,
                            data,
                            events,
                            meters,
                            source,
                            stage,
                            prompts,
                            buffers,
                            resident=resident,
                        )
                        if question:
                            data["retrieval"] = verify(data["results"])
                            assert all(data["retrieval"]["correct"]), data["retrieval"]
                    finally:
                        data["events"] = events.log
                        times = data.get("marks", {})
                        start = times.get("start", 0)
                        end = times.get("step", clock())
                        data["pre_switch_peak"] = max(
                            (max(v) for t, v in meters.samples if t < start),
                            default=0,
                        )
                        data["memory"] = [
                            (t, v)
                            for t, v in meters.samples
                            if start - 0.05 <= t <= end
                        ]
                        dump(path.with_suffix(".partial"), data)
                path.with_suffix(".partial").replace(path)
                source = 12 - source


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:]))))
