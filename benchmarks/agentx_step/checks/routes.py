# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate shard ownership on the CPU without the model adapter."""

import os
from collections import Counter

from dynamic_cp.page_plan import KINDS, Case, owner, replica

name = os.environ["AX_GROUPS"]
for reverse in (False, True):
    case = Case(name, reverse, 16, 16)
    groups = case.groups
    assert sorted(groups[0] + groups[1]) == list(range(8))
    for i in range(case.pairs):
        counts = Counter()
        for kind, part, a, b, r, s in case.fragments(i):
            d = owner(groups, kind, r, s)
            assert replica(groups, d) == s
            assert (a.rank, b.rank) == ((d, r) if reverse else (r, d))
            if kind == "kda":
                assert d // 2 == r // 2
            elif kind != "tail":
                assert d == groups[s][r % 4]
            counts[kind] += 1
        assert all(counts[k] == 16 for k in KINDS[:3])
        assert counts["tail"] == (16 if reverse else 8)
print("PASS", name, "both directions")

if name == "mixed":
    from dynamic_cp.layout import kda_rank

    for group in groups:
        order = [physical // 2 for physical in group]
        for rank, physical in enumerate(group):
            assert physical % 4 == rank
            assert kda_rank(rank, 4, order) == physical // 2
    for invalid in ([0, 0, 2, 3], [3, 2, 1], [False, 1, 2, 3], [0, 1, 2, 4]):
        try:
            kda_rank(0, 4, invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)

for reverse in (False, True):
    case = Case("view", reverse, 16, 16)
    for i in range(16):
        for kind, part, src, dst, r, s in case.fragments(i):
            if src.rank == dst.rank:
                assert src == dst
            else:
                assert dst.slot == 32 + i

for reverse in (False, True):
    case = Case("recycle", reverse, 16, 1)
    assert case.extra == 1
    for i in range(16):
        for _, _, src, dst, _, _ in case.fragments(i):
            if src.rank == dst.rank:
                assert src == dst
            elif i == 0:
                assert dst.slot == 32
            else:
                assert dst.slot // 2 == i - 1
