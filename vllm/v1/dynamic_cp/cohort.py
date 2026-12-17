# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admit a fixed cohort and stop exactly at the selected scheduler step."""

import hashlib
import json
import os
import socket
from array import array
from pathlib import Path
from time import monotonic

from vllm.v1.core.sched.interface import PauseState

from .handoff import LEASES, PageLease, observe_destruction, transfer_ids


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
                    assert sock.recv(16) == b"release"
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
        for req in reqs:
            self.commit_prefix(scheduler, req)
        self.staged = False
        self.emit("activated", begin=begin, prefix=self.prefix)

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
            self.emit("first", start=start)
        if not self.cut:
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
            else:
                self.mark = out
            self.cut = 0

    def commit(self, scheduler, out):
        if self.boundary is out:
            table = self.describe(scheduler, scheduler.running)
            self.emit("cut", table=table, steps=self.count, totals=self.totals)
        if self.first is out:
            self.emit("step")
            self.first = None
        if self.mark is out:
            self.emit("caught_up")
            self.mark = None
        if not scheduler.running and not scheduler.waiting:
            self.emit("done", steps=self.count, totals=self.totals)
