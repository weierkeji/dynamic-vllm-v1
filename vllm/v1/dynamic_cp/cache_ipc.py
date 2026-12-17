# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Make the benchmark's existing KV allocation accessible to the other workers."""

import json
from dataclasses import asdict

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlPullConnector,
)

from . import vm, worker_ops


class NixlConnector(NixlPullConnector):
    def register_kv_caches(self, kv_caches):
        cp, rank = worker_ops.ids()
        ((base, data),) = [
            (ptr, d) for ptr, d in worker_ops.storage().items() if d.tag == "kv_cache"
        ]
        size = data.handle[1]
        for t in kv_caches.values():
            store = t.untyped_storage()
            assert base <= store.data_ptr() <= base + size - store.nbytes()
        handles = vm.install(
            data, base, [size], torch.accelerator.current_device_index()
        )
        vm.handleshare(rank, f"pages{cp}", handles)
        vm.call("wipe", base, size)
        result = super().register_kv_caches(kv_caches)
        pages = self.connector_worker.pages
        record = {
            "rank": rank,
            "cp": cp,
            "base": base,
            "size": size,
            "pages": {k: asdict(v) for k, v in pages.items()},
        }
        name = f"layout-{cp}-{rank}.json"
        for folder in (vm.work, vm.node):
            (folder / name).write_text(json.dumps(record))
        return result
