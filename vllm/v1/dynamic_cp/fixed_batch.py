# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import re
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class FixedBatchScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending_cohorts = {}

    def add_request(self, request):
        match = re.search(r"fx(08|16|32|02)([a-f0-9]{12})", request.request_id)
        if not match:
            return super().add_request(request)
        expected, key = match.groups()
        cohort = self.pending_cohorts.setdefault(key, [])
        cohort.append(request)
        size = int(expected) // (2 if os.environ["LAYOUT"] == "4" else 1)
        if len(cohort) == size:
            for item in sorted(cohort, key=lambda r: r.request_id):
                super().add_request(item)
            del self.pending_cohorts[key]
            print("AX_RELEASE", key, expected, time.monotonic(), flush=True)
