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
    lease = None

    def add_request(self, request):
        if self.lease is not None:
            raise RuntimeError("Source pages are still in use")
        super().add_request(request)
        if self.pending_cohorts or not self.waiting or self.active:
            return
        from . import cohort

        path = Path(os.environ["WORK"]) / ("run-" + os.environ["PORT"])
        if path.exists():
            self.active = importlib.reload(cohort).Cohort(json.loads(path.read_bytes()))
            self.active.admit(self)

    def set_pause_state(self, pause_state):
        if pause_state == PauseState.UNPAUSED and self.active and self.active.staged:
            self.active.activate(self)
        super().set_pause_state(pause_state)

    def _build_kv_connector_meta(self, connector, scheduler_output):
        if self.active and self.active.candidate:
            self.active.before_dispatch(self, scheduler_output)
        return super()._build_kv_connector_meta(connector, scheduler_output)

    def schedule(self, *args, **kwargs):
        schedule = super().schedule
        if self.active and self.active.at_cut(self):
            out = self.active.schedule_cut(self, schedule, *args, **kwargs)
        else:
            out = schedule(*args, **kwargs)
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
        cohort = self.active
        tracked = bool(cohort and cohort.cfg.get("retirement") and self.running)
        if tracked:
            cohort.before_retire(self)
        result = super().finish_requests(*args, **kwargs)
        if not self.running and not self.waiting:
            if tracked:
                cohort.after_retire(self)
            self.active = None
        return result

    def reset_prefix_cache(self, *args, **kwargs):
        if self.lease is not None:
            if not self.lease.release(self):
                return False
            self.lease = None
        return super().reset_prefix_cache(*args, **kwargs)
