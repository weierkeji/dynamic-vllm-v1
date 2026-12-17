# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Physical devices in DCP stripe order within each replica."""

import os

MIXED = ((0, 5, 2, 7), (4, 1, 6, 3))
EVEN = ((0, 2, 4, 6), (1, 3, 5, 7))
CONTIGUOUS = ((0, 1, 2, 3), (4, 5, 6, 7))


def physical(cp, rank):
    return rank if cp == 8 else MIXED[int(os.environ["SLOT"])][rank]


def kda_rank(rank: int, size: int, order: list[int]) -> int:
    """Map a DCP stripe rank to a KDA shard at model initialization."""
    if (
        not isinstance(order, list)
        or any(type(i) is not int for i in order)
        or sorted(order) != list(range(size))
        or not 0 <= rank < size
    ):
        raise ValueError("Expected a permutation of the KDA shard ranks")
    return order[rank]


if os.environ.get("AX_GROUPS") == "even":
    MIXED = EVEN
