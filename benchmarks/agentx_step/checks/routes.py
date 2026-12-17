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
