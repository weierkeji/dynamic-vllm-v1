# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Map each logical eighth to a native page, a half page or a retained view."""

import json
from functools import lru_cache
from typing import NamedTuple

from .layout import CONTIGUOUS, EVEN, MIXED

DEVICES = range(8)
KINDS = ("kda", "mla", "index", "tail")
GROUPS = {"even": EVEN, "contiguous": CONTIGUOUS}


class View(NamedTuple):
    rank: int
    slot: int
    fmt: int  # 0 is a native P8 block. 1 and 2 select halves in P4.


def replica(groups, rank):
    return int(rank in groups[1])


def bit(kind, rank):
    return rank % 2 if kind == "kda" else rank // 4


def owner(groups, kind, r, s):
    if kind == "tail":
        if replica(groups, r) == s:
            return r
        return r ^ (4 if groups == CONTIGUOUS else 1)
    if kind == "kda":
        if groups == MIXED:
            return next(x for x in groups[s] if x // 2 == r // 2)
        return groups[s][r // 2]
    return groups[s][r % 4]


class Case(NamedTuple):
    name: str
    reverse: bool
    pairs: int
    window: int

    @property
    def groups(self):
        return GROUPS.get(self.name, MIXED)

    @property
    def alias(self):
        return self.name in ("view", "recycle")

    @property
    def extra(self):
        return self.window * (1 if self.alias else 2)

    def arrival(self, rank, i):
        """Destination of new remote pages for a split P4."""
        if i < self.window:
            return 2 * self.pairs + i
        return 2 * (i - self.window) + 1 - replica(MIXED, rank)

    def fragments(self, i):
        for k, kind in enumerate(KINDS):
            for r in DEVICES:
                for s in (0, 1):
                    d = owner(self.groups, kind, r, s)
                    lane = 0 if kind == "tail" else bit(kind, r)
                    if not self.reverse and kind == "tail" and d != r:
                        continue
                    eight = View(r, 2 * i + s, 0)
                    four = View(d, 2 * i, lane + 1)
                    if self.reverse:
                        src, dst = four, eight
                        part = 2 * k + s
                    else:
                        src, dst = eight, four
                        part = 2 * k + lane
                    if not self.alias:
                        pos = i - self.window
                        if pos < 0:
                            pos = self.pairs + i
                        dst = dst._replace(slot=2 * pos + dst.slot % 2)
                    elif r == d:
                        dst = src
                    elif not self.reverse:
                        dst = View(d, self.arrival(d, i), 0)
                    elif i < self.window:
                        dst = View(r, 2 * self.pairs + i, 0)
                    else:
                        # Reuse the released subranges of the previous P4 block.
                        tag = 2 if kind == "tail" else 2 - bit(kind, r)
                        dst = View(r, 2 * (i - self.window), tag)
                    yield kind, part, src, dst, r, s


class Geometry:
    def __init__(self, node):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.flash_pages import (
            FlashPage,
        )

        self.ranges = lru_cache(maxsize=32)(self._ranges)
        self.transfer = lru_cache(maxsize=64)(self._transfer)
        self.pages = {}
        for cp in (4, 8):
            for r in DEVICES:
                raw = json.loads((node / f"layout-{cp}-{r}.json").read_bytes())
                pages = {
                    k: FlashPage(**dict(p, base=p["base"] - raw["base"], device=0))
                    for k, p in sorted(raw["pages"].items())
                }
                assert raw["cp"] == cp and raw["rank"] == r
                assert self.pages.setdefault(cp, pages) == pages
        assert self.pages[4].keys() == self.pages[8].keys()
        (self.stride,) = {p.stride for p in self.pages[8].values()}
        assert {p.stride for p in self.pages[4].values()} == {2 * self.stride}
        self.slot = self.stride * 7
        for cp in (4, 8):
            spans = []
            for kind in KINDS:
                for fmt in [0] if cp == 8 else [1, 2]:
                    spans.extend(self.ranges(kind, fmt))
            spans.sort()
            assert spans[0][0] >= 0
            assert max(a + n for a, n in spans) <= self.slot * (8 // cp)
            assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))

    def _ranges(self, kind, fmt):
        cp = 4 if fmt else 8
        spans = []
        for p in self.pages[cp].values():
            if p.kind != kind:
                continue
            if kind == "kda":
                base = p.group * p.stride + p.base
                for size in p.kda_parts:
                    n = size * cp // 8
                    spans.append((base + (fmt == 2) * n, n))
                    base += size
            elif kind == "tail":
                off = p.base + 6 * p.stride + (fmt == 2) * self.stride
                spans.append((off, p.row_bytes))
            else:
                assert p.stripe * p.tokens_per_row == 64
                assert p.rows == 18 * p.stripe * (8 // cp)
                for block in (3, 4, 5):
                    for j in range(18):
                        row = (j * (8 // cp) + (fmt == 2)) * p.stripe
                        spans.extend(
                            (a, n) for a, n, _ in p.ranges(block, row, p.stripe)
                        )
        return spans

    def _transfer(self, kind, src, dst):
        moves = []
        for (a, n), (b, m) in zip(
            self.ranges(kind, src), self.ranges(kind, dst), strict=True
        ):
            assert n == m and (a | b | n) % 16 == 0
            if (
                moves
                and moves[-1][0] + moves[-1][2] == a
                and moves[-1][1] + moves[-1][2] == b
            ):
                x, y, size = moves.pop()
                moves.append((x, y, size + n))
            else:
                moves.append((a, b, n))
        return moves
