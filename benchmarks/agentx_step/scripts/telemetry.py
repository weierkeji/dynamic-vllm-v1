# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sample the whole device, across both worker groups and non-Torch allocations."""

import threading
from time import monotonic

import pynvml as nv


class Meters:
    def __init__(self):
        nv.nvmlInit()
        self.cards = [nv.nvmlDeviceGetHandleByIndex(r) for r in range(8)]
        self.fields = [(f, i) for f in (138, 139) for i in (0xFFFFFFFF,)]
        self.samples = []
        self.stop = threading.Event()

    def links(self):
        before = monotonic()
        counters = []
        for card in self.cards:
            data = nv.nvmlDeviceGetFieldValues(card, self.fields)
            assert len(data) == 2 and all(v.nvmlReturn == 0 for v in data)
            counters.append([v.value.ullVal for v in data])
        return dict(begin=before, end=monotonic(), kib=counters)

    def sample(self):
        return [nv.nvmlDeviceGetMemoryInfo(h).used for h in self.cards]

    def monitor(self):
        while not self.stop.is_set():
            self.samples.append((monotonic(), self.sample()))
            self.stop.wait(0.001)

    def __enter__(self):
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *unused):
        self.stop.set()
        self.thread.join()
        nv.nvmlShutdown()
