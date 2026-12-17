# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ownership of borrowed source blocks for one fixed prefill cohort."""

import json
import os
import weakref
from pathlib import Path
from time import monotonic

MODES = ("inline", "shared", "deferred")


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
