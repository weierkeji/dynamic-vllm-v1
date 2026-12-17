# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admit a fixed cohort and stop exactly at the selected scheduler step."""

import hashlib
import json
import os
import socket
from array import array
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from vllm.v1.core.sched.interface import PauseState

from .handoff import LEASES, PageLease, observe_destruction, transfer_ids


class _Cancelled(Exception):
    """Stop a tentative schedule before connector and request bookkeeping."""


class Cohort:
    def __init__(self, config):
        self.port = int(os.environ["PORT"])
        self.folder = Path(os.environ["WORK"])
        self.path = str(self.folder / "switch.sock")
        self.cfg = config
        self.cut = config["cut"]
        self.prefix = config["prefix"]
        self.staged = config.get("prepare", False)
        if self.staged:
            assert config["gate"] and not config["source"] and self.prefix > 0
        self.track = {}
        self.candidate = False
        self.previous = None
        self.boundary = self.first = self.mark = None
        self.count = 0
        self.totals = {}

    def emit(self, event, wait=False, **data):
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            if wait:
                sock.settimeout(180)
                sock.bind(f"{self.path}.{self.port}")
            try:
                message = dict(
                    port=self.port,
                    event=event,
                    now=monotonic(),
                    label=self.cfg["label"],
                    **data,
                )
                sock.sendto(json.dumps(message).encode(), self.path)
                if wait:
                    command = sock.recv(16)
                    self.decision = monotonic()
                    if command != (b"cancel" if self.candidate else b"release"):
                        raise RuntimeError("Unexpected switch decision")
            finally:
                if wait:
                    os.unlink(f"{self.path}.{self.port}")

    def describe(self, scheduler, requests):
        m = scheduler.kv_cache_manager
        return {
            self.track[r.request_id]: dict(
                committed=r.num_computed_tokens,
                pending=r.num_in_flight_tokens,
                groups=m.kv_cache_config.select_transfer_block_ids(
                    m.get_block_ids(r.request_id)
                ),
            )
            for r in requests
        }

    def admit(self, scheduler):
        reqs = list(scheduler.waiting)
        assert len(reqs) == len(self.cfg["ids"]) and not scheduler.running
        hashes = {}
        if self.cfg["gate"]:
            scheduler.set_pause_state(PauseState.PAUSED_ALL)
        for req in reqs:
            (key,) = [k for k in self.cfg["ids"] if k in req.request_id]
            self.track[req.request_id] = key
            self.totals[key] = 0
            hashes[key] = hashlib.sha256(array("I", req.prompt_token_ids)).hexdigest()
            assert hashes[key] == self.cfg["ids"][key]
            if self.prefix:
                m = scheduler.kv_cache_manager
                assert self.prefix < req.num_prompt_tokens
                blocks = m.allocate_slots(
                    req, num_new_tokens=self.prefix, delay_cache_blocks=True
                )
                assert blocks is not None
                if not self.staged:
                    self.commit_prefix(scheduler, req)
        if self.prefix:
            scheduler.kv_cache_manager.take_new_block_ids()
        self.emit(
            "admit",
            hashes=hashes,
            table=self.describe(scheduler, reqs) if self.prefix else {},
        )

    def commit_prefix(self, scheduler, req):
        req.num_computed_tokens = self.prefix
        scheduler.kv_cache_manager.cache_blocks(req, self.prefix)

    def before_retire(self, scheduler):
        self.retire_begin = monotonic()
        assert self.boundary is not None and self.cfg["source"]
        assert scheduler.pause_state == PauseState.PAUSED_ALL
        assert scheduler.lease is None and len(scheduler.running) == len(self.track)
        key = next(iter(self.cfg["ids"]))
        observe_destruction(scheduler.running, self.track, key)
        pool = scheduler.kv_cache_manager.block_pool
        self.free_before = pool.get_num_free_blocks()
        table = self.describe(scheduler, scheduler.running)
        self.transfer = {
            i for row in table.values() for i in transfer_ids(row["groups"])
        }
        if self.cfg["retirement"] in LEASES:
            scheduler.lease = PageLease(scheduler, key, self.transfer)

    def after_retire(self, scheduler):
        assert self.track.keys().isdisjoint(scheduler.requests)
        pool = scheduler.kv_cache_manager.block_pool
        free = {b.block_id for b in pool.free_block_queue.get_all_free_blocks()}
        if scheduler.lease is not None:
            scheduler.lease.check()
            assert free.isdisjoint(self.transfer)
        self.emit(
            "detached",
            begin=self.retire_begin,
            transfer=sorted(self.transfer),
            reusable=len(free & self.transfer),
            free_before=self.free_before,
            free_after=pool.get_num_free_blocks(),
        )

    def activate(self, scheduler):
        begin = monotonic()
        assert scheduler.pause_state == PauseState.PAUSED_ALL
        reqs = list(scheduler.waiting)
        assert (
            not scheduler.running and {r.request_id for r in reqs} == self.track.keys()
        )
        assert all(
            not r.num_computed_tokens and not r.num_in_flight_tokens for r in reqs
        )
        if self.cfg.get("cancel"):
            committed = json.loads((self.folder / "movement.json").read_bytes())[
                "prefix"
            ]
            assert 0 < self.prefix - committed <= 512 and committed % 64 == 0
            self.prefix = committed
        for req in reqs:
            self.commit_prefix(scheduler, req)
        self.staged = False
        self.emit("activated", begin=begin, prefix=self.prefix)

    def at_cut(self, scheduler):
        limit = scheduler.scheduler_config.long_prefill_token_threshold
        return (
            self.cfg.get("cancel")
            and self.cfg["source"]
            and self.cut
            and len(scheduler.running) == len(self.track)
            and all(
                0 < self.cut - r.num_computed_tokens <= limit for r in scheduler.running
            )
        )

    def schedule_cut(self, scheduler, schedule, *args, **kwargs):
        if not scheduler.connector or self.previous is None or scheduler.waiting:
            raise RuntimeError("Expected one outstanding prefill and a KV connector")
        step = scheduler.current_step
        seq = scheduler.sched_step_seq
        manager = scheduler.kv_cache_manager
        delayed = partial(manager.allocate_slots, delay_cache_blocks=True)
        self.candidate = True
        try:
            with patch.object(manager, "allocate_slots", delayed):
                schedule(*args, **kwargs)
        except _Cancelled:
            scheduler.current_step = step
        else:
            raise RuntimeError("Missed pre-dispatch gate")
        finally:
            self.candidate = False
        # Let the paused scheduler supply a normal connector-only output.
        out = schedule(*args, **kwargs)
        assert not out.total_num_scheduled_tokens
        assert scheduler.sched_step_seq == seq
        assert scheduler.current_step == step + 1
        return out

    def before_dispatch(self, scheduler, out):
        sizes = out.num_scheduled_tokens
        pending = self.previous.num_scheduled_tokens
        if (
            sizes.keys() != self.track.keys()
            or out.total_num_scheduled_tokens != sum(sizes.values())
            or pending.keys() != self.track.keys()
            or out.scheduled_new_reqs
            or out.scheduled_spec_decode_tokens
            or out.scheduled_encoder_inputs
            or out.preempted_req_ids
            or out.finished_req_ids
            or out.kv_cache_block_copies
            or out.has_sync_kv_loads
            or scheduler.aux_output_connector is not None
            or scheduler.ec_connector is not None
            or any(
                r.num_computed_tokens + sizes[r.request_id] != self.cut
                or self.cut >= r.num_prompt_tokens
                or r.num_in_flight_tokens != pending[r.request_id]
                for r in scheduler.running
            )
        ):
            raise RuntimeError("Only an isolated running prefill can be cancelled")
        (resume,) = {r.num_computed_tokens for r in scheduler.running}
        self.emit(
            "armed",
            wait=True,
            proposed=out.total_num_scheduled_tokens,
            resume=resume,
            pending=sum(pending.values()),
            seq=scheduler.sched_step_seq,
        )
        self.boundary = self.previous
        self.cut = 0
        scheduler.set_pause_state(PauseState.PAUSED_ALL)
        self.paused = monotonic()
        raise _Cancelled

    def issue(self, scheduler, out, paused):
        assert not self.staged
        self.count += 1
        for rid, size in out.num_scheduled_tokens.items():
            self.totals[self.track[rid]] += size
        if self.count == 1:
            self.first = out
            start = {
                self.track[r.req_id]: r.num_computed_tokens
                for r in out.scheduled_new_reqs
            }
            self.emit("first", start=start, tokens=out.total_num_scheduled_tokens)
        if not self.cut:
            return
        if self.cfg.get("cancel") and self.cfg["source"]:
            self.previous = out
            if any(r.num_computed_tokens >= self.cut for r in scheduler.running):
                raise RuntimeError("Missed cancellation boundary")
            return
        if all(r.num_computed_tokens == self.cut for r in scheduler.running):
            assert len(out.num_scheduled_tokens) == len(self.track)
            if self.cfg["source"]:
                self.emit("armed", wait=True)
                if self.cfg["drain"]:
                    self.cut = 0
                    return
                self.boundary = out
                scheduler.set_pause_state(paused)
                self.paused = monotonic()
            else:
                self.mark = out
            self.cut = 0

    def commit(self, scheduler, out):
        if self.previous is out:
            self.previous = None
        if self.boundary is out:
            completed = monotonic()
            table = self.describe(scheduler, scheduler.running)
            assert scheduler.processed_step_seq == scheduler.sched_step_seq
            self.emit(
                "cut",
                table=table,
                steps=self.count,
                totals=self.totals,
                seq=scheduler.processed_step_seq,
                decision=self.decision,
                paused=self.paused,
                completed=completed,
            )
        if self.first is out:
            self.emit("step")
            self.first = None
        if self.mark is out:
            self.emit("caught_up")
            self.mark = None
        if not scheduler.running and not scheduler.waiting:
            self.emit("done", steps=self.count, totals=self.totals)
