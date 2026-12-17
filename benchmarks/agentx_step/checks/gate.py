# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the pre-dispatch decision with a minimal scheduler double."""

import os
import sys
import tempfile
from importlib import import_module
from types import SimpleNamespace as S
from unittest.mock import Mock

sys.modules["vllm.v1.core.sched.interface"] = S(PauseState=S(PAUSED_ALL=2))
Cohort = import_module("dynamic_cp.cohort").Cohort


def run(source, field=None):
    n = 8 if source == 8 else 4
    reqids = [f"fx08-{i}" for i in range(n)]
    remain = 128 if source == 8 else 256
    prefix = 27648 - remain
    batch = [
        S(
            request_id=r,
            num_computed_tokens=prefix,
            num_prompt_tokens=55000,
            num_in_flight_tokens=512,
        )
        for r in reqids
    ]
    cfg = dict(cut=27648, source=True, cancel=True, prefix=0, label="src", ids=reqids)
    cohort = Cohort(cfg)
    cohort.track = {k: k for k in reqids}
    prev = S(num_scheduled_tokens=dict.fromkeys(reqids, 512))
    cohort.previous = prev
    cohort.totals = dict.fromkeys(reqids, prefix)
    m = S(
        allocate_slots=lambda *a, **kw: kw,
        get_block_ids=lambda x: [[], []],
        kv_cache_config=S(select_transfer_block_ids=lambda x: x),
    )
    original = m.allocate_slots
    s = S(
        scheduler_config=S(long_prefill_token_threshold=512),
        running=batch,
        waiting=[],
        current_step=45,
        sched_step_seq=36,
        processed_step_seq=35,
        connector=True,
        ec_connector=None,
        aux_output_connector=None,
        kv_cache_manager=m,
        pause_state=0,
    )
    s.set_pause_state = lambda x: setattr(s, "pause_state", x)
    candidate = S(
        total_num_scheduled_tokens=remain * n,
        num_scheduled_tokens=dict.fromkeys(reqids, remain),
        scheduled_new_reqs=[],
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        preempted_req_ids=set(),
        finished_req_ids=set(),
        kv_cache_block_copies=None,
        has_sync_kv_loads=False,
    )
    cohort.decision = 0
    cohort.emit = Mock()
    if field == "cohort":
        candidate.num_scheduled_tokens.pop(reqids[0])
    elif field == "inflight":
        batch[0].num_in_flight_tokens = 1
    elif field == "missing":
        cohort.previous = None
    elif field:
        setattr(candidate, field, True)

    def schedule():
        s.current_step += 1
        if s.pause_state:
            assert not cohort.candidate and m.allocate_slots is original
            return S(total_num_scheduled_tokens=0)
        assert m.allocate_slots() == dict(delay_cache_blocks=True)
        cohort.before_dispatch(s, candidate)
        raise AssertionError("dispatched")

    assert cohort.at_cut(s)
    try:
        result = cohort.schedule_cut(s, schedule)
    except RuntimeError:
        assert field and m.allocate_slots is original and not cohort.candidate
        assert not cohort.emit.called and not s.pause_state
        return
    assert (
        not field and result.total_num_scheduled_tokens == 0 and cohort.boundary is prev
    )
    assert s.current_step == 46 and s.sched_step_seq == 36
    assert cohort.emit.call_count == 1 and cohort.emit.call_args.args[0] == "armed"
    cohort.commit(s, result)
    assert cohort.emit.call_count == 1
    s.processed_step_seq += 1
    for r in batch:
        r.num_in_flight_tokens = 0
    cohort.commit(s, prev)
    assert cohort.emit.call_count == 2 and cohort.emit.call_args.args[0] == "cut"
    assert all(
        e["committed"] == prefix and not e["pending"]
        for e in cohort.emit.call_args.kwargs["table"].values()
    )
    assert not cohort.at_cut(s)


cases = [
    None,
    "cohort",
    "inflight",
    "missing",
    "scheduled_new_reqs",
    "scheduled_spec_decode_tokens",
    "scheduled_encoder_inputs",
    "preempted_req_ids",
    "finished_req_ids",
    "kv_cache_block_copies",
    "has_sync_kv_loads",
]
with tempfile.TemporaryDirectory() as d:
    os.environ.update(PORT="18180", WORK=d)
    for cp in [8, 4]:
        for c in cases:
            run(cp, c)
print(f"PASS {len(cases) * 2} pre-dispatch gate checks")
