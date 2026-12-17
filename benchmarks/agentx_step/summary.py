# SPDX-License-Identifier: Apache-2.0
"""Rebuild the cross-stage tables from the per-branch measurements."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

from verify import CASES, ROOT, read, verify

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/weierkeji/dynamic-vllm-v1"
STAGES = [f"S{i:02}" for i in range(17)] + ["S12X"]
METRICS = {
    "elapsed_ms": ("从切换开始到目标恢复调度，单位为 ms", 2),
    "move_gib": ("八卡权重与缓存阶段 NVLink 发送，单位为 GiB", 3),
    "full_gib": ("含排空期推理的全窗口八卡发送，单位为 GiB", 2),
    "peak_gib": ("最高单卡整卡显存，单位为 GiB", 3),
    "delta_mib": ("单卡相对自身起点的最大显存增量，单位为 MiB", 1),
}
FIELDS = [
    *METRICS,
    "weight_gib",
    "cache_gib",
    "drain_ms",
    "safety_ms",
    "weights_ms",
    "cache_ms",
    "probe_ms",
    "first_step_ms",
    "complete_ms",
]
LINKS = {
    "S00": 6,
    "S01": 7,
    "S02": 8,
    "S03": 9,
    "S04": 10,
    "S05": 11,
    "S06": 12,
    "S07": 13,
    "S08": 14,
    "S09": 15,
    "S10": 16,
    "S11": 17,
    "S12": 18,
    "S13": 20,
    "S14": 21,
    "S15": 22,
    "S16": 23,
    "S12X": 19,
}


def collect(stage, batch, source, sample="main"):
    folder = ROOT / stage
    values = [
        r
        for r in read(folder / "runs.csv")
        if r["sample"] == sample
        and int(r["batch"]) == batch
        and int(r["source"]) == source
    ]
    n = len(values)
    assert n == (3 if stage in {"S15", "S16"} else 1), (stage, batch, source, sample)
    name = (folder / "README.md").read_text().splitlines()[0].split(maxsplit=2)[2]
    row = dict(
        stage=stage,
        pr=LINKS[stage],
        name=name,
        sample=sample,
        batch=batch,
        source=source,
        target=12 - source,
        rounds=n,
    )
    for field in FIELDS:
        row[field] = median(float(v[field]) for v in values)
    row["min_ms"] = min(float(v["elapsed_ms"]) for v in values)
    row["max_ms"] = max(float(v["elapsed_ms"]) for v in values)
    for field in ("top1", "in_top5", "exact8"):
        row[field] = sum(int(v[field]) for v in values)
    row["requests"] = batch * n
    return row


def comparisons(matrix):
    for i, stage in enumerate(STAGES[1:], 1):
        parent = "S12" if stage == "S12X" else STAGES[i - 1]
        for b, d in CASES:
            old = matrix[parent, b, d]
            new = matrix[stage, b, d]
            scope = "adjacent"
            if stage in {"S01", "S02"}:
                scope = "different-work"
            if stage == "S11":
                old = collect(stage, b, d, "pair_base")
                new = collect(stage, b, d, "pair_early")
                scope = "paired"
            if stage in {"S15", "S16"}:
                old = collect(stage, b, d, "control")
                scope = "paired"
            row = dict(
                stage=stage,
                baseline=parent,
                batch=b,
                source=d,
                scope=scope,
                baseline_sample=old["sample"],
                new_sample=new["sample"],
            )
            for field in FIELDS:
                row["old_" + field] = old[field]
                row["new_" + field] = new[field]
                row["saved_" + field] = old[field] - new[field]
            row["saved_pct"] = (
                100 * (old["elapsed_ms"] - new["elapsed_ms"]) / old["elapsed_ms"]
            )
            yield row


def as_csv(rows):
    rows = list(rows)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def render(matrix):
    sections = []
    for key, (title, precision) in METRICS.items():
        lines = [
            f"## {title}",
            "",
            "| 版本与 PR | B8 正 | B8 反 | B16 正 | B16 反 | B32 正 | B32 反 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for stage in STAGES:
            group = [matrix[stage, b, d] for b, d in CASES]
            name = group[0]["name"]
            pr = LINKS[stage]
            cells = [f"[{stage} · #{pr}]({REPO}/pull/{pr}) {name}"]
            cells.extend(f"{row[key]:.{precision}f}" for row in group)
            lines.append("| " + " | ".join(cells) + " |")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def cross_checks():
    pairs = read(ROOT / "S16/pairs.csv")
    assert len(pairs) == 18
    for name, count in (
        ("drain", 18),
        ("elapsed", 18),
        ("matched", 8),
        ("complete", 9),
    ):
        assert sum(float(v[f"save_{name}_ms"]) > 0 for v in pairs) == count
    raw = read(ROOT / "S16/runs.csv")
    for pair in pairs:
        for group, col in (("control", "a4"), ("main", "cancel")):
            (row,) = [
                r
                for r in raw
                if r["batch"] == pair["batch"]
                and r["source"] == pair["source"]
                and r["sample"] == group
                and r["label"].endswith(pair["pair"])
            ]
            for key in ("drain_ms", "elapsed_ms", "matched_ms", "complete_ms"):
                assert abs(float(row[key]) - float(pair[col + "_" + key])) < 1e-5
    probes = read(ROOT / "S16/retrieval.csv")
    assert sum(int(p["correct"]) for p in probes) == 96
    assert all(p["correct"] == p["requests"] and p["errors"] == "0" for p in probes)
    life = read(ROOT / "S14/lifetime.csv")
    assert len(life) == 6 and all(
        int(v["protected_count"]) == 7 * int(v["batch"])
        and int(v["async_reusable_at_detach"]) == 0
        for v in life
    )
    held = read(ROOT / "S15/mappings.csv")
    assert all(
        float(r["resident_minus_unmapped_mib"]) == 0
        for r in held
        if r["series"] == "held1"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail on stale outputs")
    options = parser.parse_args()
    verify()
    cross_checks()
    matrix = {(s, b, d): collect(s, b, d) for s in STAGES for b, d in CASES}
    changes = list(comparisons(matrix))
    start = "<!-- BEGIN TABLES -->\n"
    end = "\n<!-- END TABLES -->"
    report = (HERE / "RESULTS.md").read_text()
    assert report.count(start) == report.count(end) == 1
    prefix = report.split(start)[0]
    suffix = report.split(end)[1]
    outputs = {
        "matrix.csv": as_csv(matrix.values()),
        "comparisons.csv": as_csv(changes),
        "RESULTS.md": prefix + start + render(matrix) + end + suffix,
    }
    for name, value in outputs.items():
        path = HERE / name
        if options.check:
            assert path.read_text() == value, f"stale {name}"
        else:
            path.write_text(value)
    print(
        f"PASS {len(matrix)} conditions, {len(changes)} comparisons, "
        "18 pairs, 96 probes"
    )


if __name__ == "__main__":
    main()
