# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Physical devices in DCP stripe order within each replica."""

import os

EVEN = ((0, 2, 4, 6), (1, 3, 5, 7))
CONTIGUOUS = ((0, 1, 2, 3), (4, 5, 6, 7))


def physical(cp, rank):
    return rank if cp == 8 else EVEN[int(os.environ["SLOT"])][rank]


MIXED = EVEN
