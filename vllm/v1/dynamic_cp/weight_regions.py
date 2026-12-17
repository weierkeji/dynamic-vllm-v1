# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
def weights(i):
    params = i["params"]
    unique = {}
    for k, v in params.items():
        p, n = v[:2]
        if not v[5]:
            assert k.endswith(("W_UV", "W_UK_T")), k
            assert any(
                t[5] and t[0] <= p and p + n <= t[0] + t[1] and t[1] == 2 * n
                for t in params.values()
            ), k
            continue
        unique[k] = v
    regions = sorted(set((v[0], v[0] + v[1]) for v in unique.values()))
    assert all(a[1] <= b[0] for a, b in zip(regions, regions[1:]))
    return unique
