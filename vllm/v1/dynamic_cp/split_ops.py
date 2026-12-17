# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scoped GLM readers for one transferred cohort in an isolated worker."""

import ctypes
from collections import Counter

import torch

from vllm import _custom_ops as ops
from vllm.utils import deep_gemm
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl

from . import vm
from .cache_transfer import launch


class Readers:
    def __init__(self, w, cp, stripes, state, checked):
        self.worker = w
        self.cp = cp
        self.stripes = stripes
        self.state = state
        self.check = checked
        self.calls = Counter()
        self.seen = set()
        self.errors = torch.zeros(4, device="cuda", dtype=torch.int64)
        self.restore = []
        self.layouts = {}
        base = w.cache_bases[cp, w.ax_info["gpu"]]
        for name, page in w.geometry.pages[cp].items():
            if page.kind not in ("mla", "index"):
                continue
            offsets = [w.geometry.pages[p][name].base for p in (4, 8)]
            self.layouts[page.kind, base + page.base] = (page, *offsets)
        assert len(self.layouts) == 24
        self.fn = ctypes.CDLL(str(vm.work / "read.so")).read_split
        ptr, num = ctypes.c_void_p, ctypes.c_int
        self.fn.argtypes = (
            [num] * 2 + [ptr] * 2 + [num] * 5 + [ptr] * 4 + [num] * 3 + [ptr]
        )

    def gather(self, index, cache, out, scales=None, blocks=None, starts=None):
        kind = "index" if index else "mla"
        page, off4, off8 = self.layouts[kind, cache.data_ptr()]
        assert cache.stride(0) * cache.element_size() == (
            page.kernel_stride if index else page.stride
        )
        decode = blocks is None
        if decode:
            n, stride, total = 0, 0, page.blocks * page.rows
        else:
            n, stride, total = len(blocks), blocks.stride(0), len(out)
            assert blocks.dtype == starts.dtype == torch.int32
            assert starts.is_contiguous() and blocks.stride(1) == 1
            assert out.is_contiguous() and out.stride(0) == (128 if index else 576)
        rc = self.fn(
            index,
            decode,
            self.stripes.data_ptr(),
            cache.data_ptr(),
            page.rows,
            page.stride,
            off4,
            off8,
            self.cp,
            out.data_ptr(),
            scales.data_ptr() if scales is not None else None,
            blocks.data_ptr() if not decode else None,
            starts.data_ptr() if not decode else None,
            n,
            stride,
            total,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(("split gather", rc))
        self.calls[kind + ("_decode" if decode else "_prefill")] += 1
        self.seen.add((kind, cache.data_ptr()))

    def compare(self, i, left, right):
        a = left.view(torch.int32)
        b = right.view(torch.int32)
        assert a.shape == b.shape
        rows = max(1, (4 << 20) // a[0].numel())
        for x, y in zip(a.split(rows), b.split(rows), strict=True):
            self.errors[i].add_((x != y).sum(dtype=torch.int32))

    def bind(self, target, name, replacement):
        self.restore.append((target, name, getattr(target, name)))
        setattr(target, name, replacement)

    def install(self):
        runner = self.worker.model_runner.model_state
        preprocess = runner.preprocess_state
        mla = ops.cp_gather_and_upconvert_fp8_kv_cache
        index = ops.cp_gather_indexer_k_quant_cache
        decode = FlashMLASparseImpl._forward_fp8_kv_mixed_batch
        logits = deep_gemm.fp8_fp4_paged_mqa_logits

        def advance(*args, **kw):
            # Align mode advances mutable KDA state once before the first chunk.
            if self.state:
                for plan, rows in self.state:
                    launch(self.worker, plan, rows)
                self.state = []
                self.calls["advance"] += 1
            return preprocess(*args, **kw)

        def read_mla(cache, out, blocks, starts, count):
            assert count == len(blocks)
            self.gather(False, cache, out, blocks=blocks, starts=starts)
            if self.check:
                ref = torch.empty_like(out)
                mla(cache, ref, blocks, starts, count)
                self.compare(0, out, ref)

        def read_index(cache, keys, scales, blocks, starts):
            if self.check:
                keys.zero_()
                scales.zero_()
            self.gather(True, cache, keys, scales, blocks, starts)
            if self.check:
                a, b = torch.zeros_like(keys), torch.zeros_like(scales)
                index(cache, a, b, blocks, starts)
                self.compare(1, keys, a)
                self.compare(2, scales, b)

        def decode_mla(layer, q, cache, *args, **kw):
            # FlashMLA expects a single base pointer for the current layer.
            compact = torch.empty_like(cache, memory_format=torch.contiguous_format)
            self.gather(False, cache, compact)
            if self.check:
                self.compare(3, compact, cache)
            return decode(layer, q, compact, *args, **kw)

        def decode_index(q, cache, weights, lens, table, *args, **kw):
            page = self.layouts["index", cache.data_ptr()][0]
            factor = page.rows // page.kernel_rows
            stride = page.stride // page.kernel_stride
            compact = cache.new_empty((page.blocks * factor, page.kernel_rows, 1, 132))
            self.gather(True, cache, compact)
            if self.check:
                native = cache.as_strided(
                    (page.blocks, factor, page.kernel_rows, 1, 132),
                    (page.stride, page.kernel_stride, 132, 132, 1),
                )
                self.compare(3, compact.view_as(native), native)
            mapped = table // stride * factor + table % stride
            return logits(q, compact, weights, lens, mapped, *args, **kw)

        self.bind(runner, "preprocess_state", advance)
        self.bind(ops, "cp_gather_and_upconvert_fp8_kv_cache", read_mla)
        self.bind(ops, "cp_gather_indexer_k_quant_cache", read_index)
        self.bind(FlashMLASparseImpl, "_forward_fp8_kv_mixed_batch", decode_mla)
        self.bind(deep_gemm, "fp8_fp4_paged_mqa_logits", decode_index)

    def close(self):
        torch.accelerator.synchronize()
        for obj, name, previous in reversed(self.restore):
            setattr(obj, name, previous)
        self.restore.clear()
        return dict(
            calls=dict(self.calls),
            seen=len(self.seen),
            errors=self.errors.tolist(),
            checked=self.check,
        )
