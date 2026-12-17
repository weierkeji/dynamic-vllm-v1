# SPDX-License-Identifier: Apache-2.0
"""Check published switch, device and request aggregates without GPUs."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
CASES = [(b, cp) for b in (8, 16, 32) for cp in (8, 4)]


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["sample"], row["label"], int(row["batch"]), int(row["source"])


def group(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return groups


def check(folder):
    runs, cards, requests = (
        group(read(folder / f"{name}.csv")) for name in ("runs", "cards", "requests")
    )
    assert runs.keys() == cards.keys() == requests.keys()
    main = Counter((b, cp) for mode, _, b, cp in runs if mode == "main")
    rounds = 3 if folder.name in {"S15", "S16"} else 1
    assert main == Counter(dict.fromkeys(CASES, rounds)), folder
    for k, records in runs.items():
        (row,) = records
        dev, req = cards[k], requests[k]
        assert sorted(int(d["rank"]) for d in dev) == list(range(8)), k
        assert sorted(int(d["index"]) for d in req) == list(range(k[2])), k
        for field in ("top1", "in_top5", "exact8"):
            assert all(r[field] in ("0", "1") for r in req)
            assert sum(int(r[field]) for r in req) == int(row[field]), k
        assert 0 <= float(row["drain_ms"]) <= float(row["elapsed_ms"])
        assert float(row["elapsed_ms"]) <= float(row["complete_ms"])
        expected = {}
        for name, field in [
            ("weight", "weights_tx_mib"),
            ("cache", "cache_tx_mib"),
            ("full", "tx_mib"),
        ]:
            expected[name + "_gib"] = sum(float(d[field]) for d in dev) / 1024
        expected["move_gib"] = expected["weight_gib"] + expected["cache_gib"]
        expected["peak_gib"] = max(float(d["peak_mib"]) for d in dev) / 1024
        expected["delta_mib"] = max(float(d["extra_mib"]) for d in dev)
        for name, num in expected.items():
            assert math.isclose(float(row[name]), num, abs_tol=1e-7), (folder, k, name)
        for d in dev:
            assert math.isclose(
                float(d["tx_mib"]),
                sum(
                    float(d[f"{step}_tx_mib"])
                    for step in ("drain", "weights", "cache", "retire")
                ),
                abs_tol=1e-6,
            ), k
    return len(runs), sum(map(len, cards.values())), sum(map(len, requests.values()))


def verify():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    counts = [check(f) for f in sorted(ROOT.glob("S*")) if f.is_dir()]
    assert counts
    runs, cards, requests = map(sum, zip(*counts, strict=True))
    print(f"PASS {len(counts)} stages, {runs} runs, {cards} cards, {requests} requests")


if __name__ == "__main__":
    verify()
