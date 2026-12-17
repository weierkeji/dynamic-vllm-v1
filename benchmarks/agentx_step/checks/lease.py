# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test the actual lease against a small reference-counting block pool."""

import os
import tempfile
from types import SimpleNamespace

from dynamic_cp.handoff import PageLease, marker


class Pool:
    def __init__(self):
        self.blocks = [SimpleNamespace(is_null=False, ref_cnt=1) for _ in range(17)]

    def touch(self, blocks):
        for b in blocks:
            b.ref_cnt += 1

    def get_num_free_blocks(self):
        return sum(b.ref_cnt == 0 for b in self.blocks)

    def free_blocks(self, blocks):
        for b in blocks:
            b.ref_cnt -= 1
            assert b.ref_cnt >= 0


with tempfile.TemporaryDirectory() as work:
    os.environ["WORK"] = work
    pool = Pool()
    scheduler = SimpleNamespace(kv_cache_manager=SimpleNamespace(block_pool=pool))
    lease = PageLease(scheduler, "cohort", range(7))
    pool.free_blocks(pool.blocks)
    lease.check()
    assert pool.get_num_free_blocks() == 10 and not lease.release(scheduler)
    marker("cohort", "closed").touch()
    assert lease.release(scheduler) and pool.get_num_free_blocks() == 17
    assert not lease.release(scheduler) and marker("cohort", "returned").is_file()
print("PASS held 7, returned 17, no double free")
