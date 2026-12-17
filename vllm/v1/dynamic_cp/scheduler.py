# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Control admission for a single live cohort per producer."""

import importlib
import json
import os
from pathlib import Path

from vllm.v1.core.sched.interface import PauseState

from .fixed_batch import FixedBatchScheduler


class OnlineScheduler(FixedBatchScheduler):
    active = None

    def add_request(self, request):
        super().add_request(request)
        if self.pending_cohorts or not self.waiting or self.active:
            return
        from . import cohort

        path = Path(os.environ["WORK"]) / ("run-" + os.environ["PORT"])
        if path.exists():
            self.active = importlib.reload(cohort).Cohort(json.loads(path.read_bytes()))
            self.active.admit(self)

    def schedule(self, *args, **kwargs):
        out = super().schedule(*args, **kwargs)
        if self.active and out.num_scheduled_tokens:
            self.active.issue(self, out, PauseState.PAUSED_ALL)
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        result = super().update_from_output(scheduler_output, model_runner_output)
        if self.active:
            self.active.commit(self, scheduler_output)
            if not self.running and not self.waiting:
                self.active = None
        return result

    def finish_requests(self, *args, **kwargs):
        result = super().finish_requests(*args, **kwargs)
        if not self.running and not self.waiting:
            self.active = None
        return result
