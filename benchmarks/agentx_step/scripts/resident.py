# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the A4 baseline with resident P4 aliases across P8 to P4 to P8 trips."""

import asyncio
import os
import sys
from time import monotonic

import trial
from client_online import dump, node, rpc
from telemetry import Meters


async def snapshot(meters, *, bound):
    cards = sorted(await rpc(4, "online_mapping_state"), key=lambda row: row["r"])
    assert [row["r"] for row in cards] == list(range(8))
    assert all(bool(row["mappings"]) == bound for row in cards)
    return dict(cards=cards, used=meters.sample())


async def transition(bind):
    with Meters() as meters:
        before = await snapshot(meters, bound=not bind)
        start = monotonic()
        if bind:
            workers = await rpc(4, "online_bind", mode="alias")
        else:
            workers = await rpc(4, "unbind")
        elapsed_ms = (monotonic() - start) * 1000
        after = await snapshot(meters, bound=bind)
    readings = [before["used"], after["used"], *(v for _, v in meters.samples)]
    return dict(
        before=before,
        after=after,
        peak=list(map(max, zip(*readings, strict=True))),
        elapsed_ms=elapsed_ms,
        workers=workers,
    )


async def main(labels):
    handoff = os.environ.setdefault("HANDOFF", "async_lease")
    if handoff != "async_lease" or os.environ.get("ONE_WAY"):
        raise ValueError("A4 requires async_lease round trips")
    if (
        not labels
        or len(set(labels)) != len(labels)
        or any(not label.replace("_", "").isalnum() for label in labels)
    ):
        raise ValueError("Provide a distinct label for each round trip")
    path = node / f"{labels[0]}-mappings.json"
    if path.exists() or any(
        (node / f"{label}-9-{cp}.json").exists() for label in labels for cp in (8, 4)
    ):
        raise FileExistsError("Use new labels for each series")
    record = dict(labels=labels, bind=await transition(True))
    dump(path, record)
    for label in labels:
        await trial.main(label, 8, [9], resident=True)
    # Only unmap after the final switch back to P8 and all reader closures.
    record["unbind"] = await transition(False)
    dump(path, record)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or ["a4"]))
