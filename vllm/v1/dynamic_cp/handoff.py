# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ownership of borrowed source blocks for one fixed prefill cohort."""

import json
import os
import weakref
from pathlib import Path
from time import monotonic

LEASES = ("sync_lease", "async_lease")
MODES = ("inline", "shared", *LEASES)


def transfer_ids(groups):
    row = [b[-4] for b in groups[:3]] + groups[3][:3] + groups[4]
    assert len(row) == 7 and min(row) > 0
    return row


def marker(key, event):
    return Path(os.environ["WORK"]) / f"{key}.{event}"


def observe_destruction(requests, track, key):
    # Neither the observer nor the lease may retain a Request.
    times = {}
    count = len(requests)

    def record(rid):
        times[rid] = monotonic()
        if len(times) == count:
            marker(key, "destroyed").write_text(json.dumps(times))

    for req in requests:
        handle = weakref.finalize(req, record, track[req.request_id])
        handle.atexit = False


class PageLease:
    def __init__(self, scheduler, key, ids):
        self.key = key
        pool = scheduler.kv_cache_manager.block_pool
        self.blocks = [pool.blocks[i] for i in ids]
        assert all(not b.is_null and b.ref_cnt > 0 for b in self.blocks)
        pool.touch(self.blocks)

    def check(self):
        assert all(b.ref_cnt == 1 for b in self.blocks)

    def release(self, scheduler):
        permit = marker(self.key, "closed")
        if not permit.exists():
            return False
        begin = monotonic()
        self.check()
        pool = scheduler.kv_cache_manager.block_pool
        before = pool.get_num_free_blocks()
        pool.free_blocks(reversed(self.blocks))
        end = monotonic()
        released = pool.get_num_free_blocks() - before
        assert released == len(self.blocks) and all(b.ref_cnt == 0 for b in self.blocks)
        permit.unlink()
        marker(self.key, "returned").write_text(
            json.dumps(dict(begin=begin, end=end, blocks=released))
        )
        return True
