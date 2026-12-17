# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from time import monotonic


def action(w, op, cp, rank):
    assert cp in (4, 8)
    if op == "capture":
        if not hasattr(w, "step_records"):
            runner = w.model_runner
            native = runner.execute_model

            def record(scheduler_output, *args, **kwargs):
                t = monotonic()
                numbers = scheduler_output.num_scheduled_tokens
                if numbers and any("fx" in k for k in numbers):
                    w.step_records.append((t, dict(numbers)))
                return native(scheduler_output, *args, **kwargs)

            runner.execute_model = record
        w.step_records = []
        return dict(rank=rank, pid=os.getpid())
    steps = w.step_records
    return dict(
        rank=rank,
        pid=os.getpid(),
        total=len(steps),
        first=steps[0] if steps else None,
        counts=[(t, len(v), sum(v.values())) for t, v in steps],
        rows=steps if rank == 0 else None,
    )
