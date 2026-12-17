# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Address the per-layer pages of a TP1 GLM-5.3-Flash producer and consumer."""

from dataclasses import dataclass
from math import prod
from typing import Literal


@dataclass(frozen=True)
class FlashPage:
    kind: Literal["mla", "index", "kda", "tail"]
    group: int
    base: int
    blocks: int
    stride: int
    rows: int
    row_bytes: int
    tokens_per_row: int
    kernel_rows: int
    kernel_stride: int
    stripe: int  # Rows per DCP stripe, zero for replicated layers.
    format: str
    memory: Literal["VRAM", "DRAM"]
    device: int
    kda_shards: int = 1
    kda_parts: tuple[int, ...] = ()

    def validate(self) -> None:
        if (
            min(
                self.base,
                self.blocks,
                self.stride,
                self.rows,
                self.row_bytes,
                self.tokens_per_row,
                self.kernel_rows,
                self.kernel_stride,
            )
            <= 0
        ):
            raise ValueError("Invalid Flash transfer page extent")
        if self.group < 0 or self.device < 0 or self.stripe < 0:
            raise ValueError("Invalid Flash transfer page addressing")
        if (
            self.rows % self.kernel_rows
            or self.kernel_stride < self.kernel_rows * self.row_bytes
        ):
            raise ValueError("Invalid Flash transfer kernel page")
        last_end = (
            self.rows // self.kernel_rows - 1
        ) * self.kernel_stride + self.kernel_rows * self.row_bytes
        if last_end > self.stride:
            raise ValueError("Flash transfer page exceeds the manager block stride")
        if self.kda_shards < 1 or (
            self.kda_shards != 1 and (self.kind != "kda" or not self.kda_parts)
        ):
            raise ValueError("Invalid Flash KDA head shard count")
        if self.kda_parts and (
            self.kind != "kda"
            or min(self.kda_parts) <= 0
            or sum(self.kda_parts) != self.row_bytes
        ):
            raise ValueError("Invalid Flash KDA state components")
        if self.kind == "index" and self.row_bytes != 132:
            raise ValueError("Expected 128 FP8 index keys and one FP32 scale per pool")
        if self.kind in ("tail", "kda") and (self.rows != 1 or self.stripe):
            raise ValueError("KDA states and K-pool rings require one unstriped row")

    def ranges(self, block: int, row: int, count: int) -> list[tuple[int, int, int]]:
        if not 0 < block < self.blocks or not 0 <= row < self.rows:
            raise ValueError("Flash transfer block/row lies outside the cache")
        kernel, offset = divmod(row, self.kernel_rows)
        if not 0 < count <= self.kernel_rows - offset:
            raise ValueError("Flash transfer crosses a kernel page")
        address = self.base + block * self.stride + kernel * self.kernel_stride
        if self.kind == "index":
            # All keys in a kernel page precede the plane of per-pool scales.
            return [
                (address + offset * 128, count * 128, self.device),
                (address + self.kernel_rows * 128 + offset * 4, count * 4, self.device),
            ]
        return [
            (address + offset * self.row_bytes, count * self.row_bytes, self.device)
        ]


def kda_layout(shapes, dtype_sizes, shards: int, dim_first: bool):
    conv, recurrent = shapes
    heads, head_dim, value_dim = recurrent
    channels, history = conv if dim_first else conv[::-1]
    if (
        len(conv) != 2
        or heads <= 0
        or head_dim != value_dim
        or channels != 3 * heads * head_dim
        or history <= 0
        or shards < 1
    ):
        raise ValueError("Incompatible GLM KDA state layout")
    global_conv = (channels * shards, history)
    if not dim_first:
        global_conv = global_conv[::-1]
    global_shapes = (global_conv, (heads * shards, head_dim, value_dim))
    plane = heads * head_dim * dtype_sizes[0]
    parts = (plane * history,) * 3 if dim_first else (plane,) * (3 * history)
    return global_shapes, (*parts, prod(recurrent) * dtype_sizes[1])


def validate_pair(dst: FlashPage, src: FlashPage, world: int) -> None:
    if (
        (src.kind, src.tokens_per_row, src.format, src.memory)
        != (dst.kind, dst.tokens_per_row, dst.format, "VRAM")
        or dst.kda_shards != 1
        or src.kda_shards not in (1, world)
        or src.row_bytes * src.kda_shards != dst.row_bytes
        or (
            src.kda_shards > 1
            and tuple(n * world for n in src.kda_parts) != dst.kda_parts
        )
    ):
        raise ValueError("Incompatible Flash producer and consumer page formats")


def page_reads(
    dst: FlashPage,
    src: FlashPage,
    dst_ids: list[int],
    src_ids: list[int],
    cached_blocks: int,
    tokens: int,
    rank: int,
    world: int,
):
    if cached_blocks < 0 or tokens < 0 or not 0 <= rank < world:
        raise ValueError("Invalid transfer prefix or rank")
    if src.kda_shards > 1:
        validate_pair(dst, src, world)
        if not dst_ids:
            return
        if len(dst_ids) != 1 or len(src_ids) != 1:
            raise ValueError("Expected one clipped KDA state block on each side")
        local = dst.ranges(dst_ids[0], 0, 1)[0][0]
        remote = src.ranges(src_ids[0], 0, 1)[0][0]
        left, right = [], []
        for size in src.kda_parts:
            left.append((local + rank * size, size, dst.device))
            right.append((remote, size, src.device))
            local += size * world
            remote += size
        yield left, right
        return
    if dst.kind in ("kda", "tail"):
        if rank == 0 and dst_ids:
            if len(dst_ids) != 1 or len(src_ids) != 1:
                raise ValueError("Expected one clipped KDA state or ring block")
            yield dst.ranges(dst_ids[0], 0, 1), src.ranges(src_ids[0], 0, 1)
        return
    if not src.stripe and rank != 0:
        return
    # Incomplete pools live in the separate tail ring.
    end = tokens // dst.tokens_per_row
    start = cached_blocks * dst.rows
    if start + len(dst_ids) * dst.rows < end:
        raise ValueError("Consumer block table does not cover the transferred prefix")
    row = start
    while row < end:
        local_row = row
        count = end - row
        if src.stripe:
            stripe_index, offset = divmod(row, src.stripe)
            owner = stripe_index % world
            if owner != rank:
                row += ((rank - owner) % world) * src.stripe - offset
                continue
            local_row = (stripe_index // world) * src.stripe + offset
            count = min(count, src.stripe - offset)
        src_block, s_off = divmod(local_row, src.rows)
        dst_block, d_off = divmod(row, dst.rows)
        if src_block >= len(src_ids):
            raise ValueError(
                "Producer block table does not cover the transferred prefix"
            )
        count = min(
            count,
            src.kernel_rows - s_off % src.kernel_rows,
            dst.kernel_rows - d_off % dst.kernel_rows,
        )
        yield (
            dst.ranges(dst_ids[dst_block - cached_blocks], d_off, count),
            src.ranges(src_ids[src_block], s_off, count),
        )
        row += count
