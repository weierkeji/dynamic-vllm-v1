# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL page addressing for TP1 GLM-5.3-Flash PCP/DCP to HiSparse."""

import time
from collections import defaultdict

import msgspec
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.flash_pages import (
    FlashPage,
    kda_layout,
    page_reads,
    validate_pair,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlHandshakePayload,
    ReqMeta,
    compute_nixl_compatibility_hash,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

logger = init_logger(__name__)


class Glm5NextPullWorker(NixlPullConnectorWorker):
    def _sync_block_size_with_kernel(self) -> None:
        # Request block IDs address the individual managers. There is no
        # single physical/logical page ratio shared by KDA, K-pool and MLA.
        self._logical_num_blocks = self.num_blocks

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        if (
            self.model_config.hf_text_config.model_type != "glm5_next_text"
            or self.world_size != 1
            or self.pp_size != 1
            or self.pcp_size != self.dcp_size
            or self.use_host_buffer
            or self._bidirectional_kv_xfer_enabled
        ):
            raise ValueError(
                "Flash page transfers require GLM-5.3-Flash, TP1/PP1 "
                "and matching PCP/DCP"
            )
        self.transfer_topo = TransferTopology(
            tp_rank=self.transfer_tp_rank,
            tp_size=self.transfer_tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=True,
            total_num_kv_heads=1,
            attn_backends=self.attn_backends,
            dcp_size=self.dcp_size,
            is_mamba=True,
        )
        self.pages = {}
        self.peer_pages: dict[str, dict[int, dict[str, FlashPage]]] = {}
        self.device_kv_caches = kv_caches
        counts = {
            name: self.kv_cache_config.num_blocks_of(t)
            for t in self.kv_cache_config.kv_cache_tensors
            for name in t.layers
        }
        regions = defaultdict(set)
        for name, spec in self._layer_specs.items():
            cache = kv_caches[name]
            blocks = counts[name]
            if cache.ndim != 4 or cache.shape[0] % blocks:
                raise ValueError(
                    f"Unexpected manager cache view for {name}: {cache.shape}"
                )
            stride = cache.stride(0) * cache.element_size() * (cache.shape[0] // blocks)
            device = max(cache.get_device(), 0)
            memory = "DRAM" if cache.device.type == "cpu" else "VRAM"
            if memory == "VRAM":
                self.device_id = device
                storage = cache.untyped_storage()
                start, size = storage.data_ptr(), storage.nbytes()
            else:
                # The CPU allocation includes an unpinned prefix for alignment.
                layer = self.vllm_config.compilation_config.static_forward_context[name]
                pool = layer.hisparse_cache.runtime.registered_host_pool
                start, size = pool.data_ptr(), pool.nbytes
            regions[memory].add((start, size, device, ""))
            ratio, stripe, rows, kernel_rows = 1, 0, 1, 1
            kda_shards, kda_parts = 1, ()
            if isinstance(spec, (MambaSpec, CircularBufferSpec)):
                kind = "kda" if isinstance(spec, MambaSpec) else "tail"
                if not cache[0].is_contiguous():
                    raise ValueError(f"Expected a contiguous state for {name}")
                width = spec.real_page_size_bytes
                kernel_stride = width
                if isinstance(spec, MambaSpec):
                    layer = self.vllm_config.compilation_config.static_forward_context[
                        name
                    ]
                    group = getattr(layer, "kda_pcp_group", None)
                    kda_shards = group.world_size if group is not None else 1
                    shapes, kda_parts = kda_layout(
                        spec.shapes,
                        tuple(map(get_dtype_size, spec.dtypes)),
                        kda_shards,
                        is_conv_state_dim_first(),
                    )
                    fmt = str((shapes, spec.dtypes))
                else:
                    fmt = str((spec.num_heads, spec.num_states, spec.dtype))
            elif isinstance(spec, MLAAttentionSpec):
                ratio = int(spec.tokens_per_state)
                rows = spec.block_size // ratio
                width = spec.state_content_size_bytes
                fmt = str((spec.dtype, spec.cache_dtype_str, width))
                if (
                    spec.num_heads != 1
                    or cache.stride(-2) * cache.element_size() != width
                ):
                    raise ValueError(f"Expected contiguous single-head rows for {name}")
                if spec.cache_role == SparseCacheRole.INDEXER:
                    kind = "index"
                    bound = self.vllm_config.compilation_config.static_forward_context[
                        name
                    ].kv_cache
                    kernel_rows = bound.shape[1]
                    kernel_stride = bound.stride(0) * bound.element_size()
                else:
                    kind = "mla"
                    kernel_rows = rows
                    kernel_stride = rows * width
                if self.dcp_size > 1 and spec.dcp_sharded:
                    interleave = (
                        self.vllm_config.parallel_config.cp_kv_cache_interleave_size
                    )
                    if interleave % ratio:
                        raise ValueError(f"CP stripe splits an index pool for {name}")
                    stripe = interleave // ratio
            else:
                raise ValueError(f"Unknown Flash cache spec for {name}")
            page = FlashPage(
                kind,
                self.kv_cache_config.transfer_group_index_by_layer[name],
                cache.data_ptr(),
                blocks,
                stride,
                rows,
                width,
                ratio,
                kernel_rows,
                kernel_stride,
                stripe,
                fmt,
                memory,
                device,
                kda_shards,
                kda_parts,
            )
            page.validate()
            end = (
                page.base
                + (blocks - 1) * stride
                + (rows // kernel_rows - 1) * kernel_stride
                + kernel_rows * width
            )
            if page.base < start or end > start + size:
                raise ValueError(f"Flash page {name} exceeds its registered range")
            self.pages[name] = page
        for memory, ranges in regions.items():
            descs = self.nixl_wrapper.get_reg_descs(sorted(ranges), memory)
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
            self._registered_descs.append(descs)
        pages = list(self.pages.values())
        self.compat_hash = compute_nixl_compatibility_hash(
            self.vllm_config, self.backend_name, transfer_mode=self._TRANSFER_MODE
        )
        metadata = NixlAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.nixl_wrapper.get_agent_metadata(),
            kv_caches_base_addr=[p.base for p in pages],
            device_id=self.device_id,
            num_blocks=self.num_blocks,
            block_lens=[p.row_bytes for p in pages],
            block_strides=[p.stride for p in pages],
            kv_cache_layout=self.kv_cache_layout,
            block_size=self.block_size,
            ssm_sizes=self._mamba_ssm_size,
            attn_backend_name=self.backend_name,
            physical_blocks_per_logical_kv_block=1,
            dcp_size=self.dcp_size,
            pcp_size=self.pcp_size,
            flash_pages=self.pages,
        )
        self.xfer_handshake_metadata = NixlHandshakePayload(
            compatibility_hash=self.compat_hash,
            agent_metadata_bytes=msgspec.msgpack.encode(metadata),
        )
        logger.info(
            "NIXL registered %d Flash layers across %s", len(pages), sorted(regions)
        )

    def add_remote_agent(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_rank: int = 0,
        remote_tp_size: int = 1,
        remote_dcp_size: int = 1,
    ) -> str:
        remote = nixl_agent_meta.flash_pages
        if (
            remote is None
            or remote.keys() != self.pages.keys()
            or self.dcp_size != 1
            or nixl_agent_meta.pcp_size != remote_tp_size
            or nixl_agent_meta.dcp_size != remote_dcp_size
            or remote_dcp_size != remote_tp_size
        ):
            raise ValueError("Incompatible Flash P/D topology or layer names")
        groups = {page.group for page in remote.values()}
        if groups != set(range(len(groups))):
            raise ValueError("Invalid Flash producer cache group IDs")
        for name, dst in self.pages.items():
            src = remote[name]
            src.validate()
            validate_pair(dst, src, remote_tp_size)
        agent = self._add_notif_only_remote_agent(
            nixl_agent_meta, remote_tp_size, remote_dcp_size
        )
        self.peer_pages.setdefault(nixl_agent_meta.engine_id, {})[remote_tp_rank] = (
            remote
        )
        return agent

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None
        peer = meta.remote
        if (
            peer.engine_id not in self._remote_agents
            or peer.engine_id in self._invalid_remote_engines
        ):
            return super()._read_blocks_for_req(req_id, meta)
        self._engine_last_active[peer.engine_id] = time.perf_counter()
        if meta.awaiting_kvs or any(meta.local_block_ids):
            self._recving_transfers.setdefault(req_id, [])
        # All scheduled rows are copied exactly. The unused part of a trailing
        # page has no logical slot in this request.
        meta.region_blocks_to_zero = []
        handle = None
        try:
            participants = self.peer_pages[peer.engine_id]
            if len(participants) != meta.dcp_size:
                raise ValueError("Incomplete Flash producer rank set")
            for rank, pages in participants.items():
                agent = self._remote_agents[peer.engine_id][0, rank]
                notif = f"{peer.request_id}:1".encode()
                if not any(meta.local_block_ids):
                    self.nixl_wrapper.send_notif(agent, notif_msg=notif)
                    continue
                reads = defaultdict(lambda: ([], []))
                if meta.local_block_ids:
                    if (
                        peer.num_tokens is None
                        or not 0 < peer.num_tokens <= self.model_config.max_model_len
                    ):
                        raise ValueError("Missing or invalid remote Flash token count")
                    for name, dst in self.pages.items():
                        src = pages[name]
                        group = self.kv_cache_config.transfer_group_ids[dst.group]
                        local_desc, remote_desc = reads[dst.memory]
                        for left, right in page_reads(
                            dst,
                            src,
                            meta.local_block_ids[dst.group],
                            peer.block_ids[src.group],
                            meta.local_num_computed_blocks[group],
                            peer.num_tokens,
                            rank,
                            meta.dcp_size,
                        ):
                            local_desc.extend(left)
                            remote_desc.extend(right)
                for memory, (local_desc, remote_desc) in reads.items():
                    if not local_desc:
                        continue
                    handle = self.nixl_wrapper.initialize_xfer(
                        "READ",
                        self.nixl_wrapper.get_xfer_descs(local_desc, memory),
                        self.nixl_wrapper.get_xfer_descs(remote_desc, "VRAM"),
                        agent,
                    )
                    self.nixl_wrapper.transfer(handle)
                    self._recving_transfers[req_id].append(handle)
                    handle = None
                self._pending_recv_notifs.setdefault(req_id, []).append((agent, notif))
        except Exception as error:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=req_id,
                msg="Flash page read failed",
                error=error,
                dst_engine_id=peer.engine_id,
            )
            if not self._handle_failed_transfer(req_id, handle, self._recv_failures):
                self._recving_transfers[req_id].append(handle)

    def _cleanup_remote_engine(self, engine_id, *, log_eviction=True):
        self.peer_pages.pop(engine_id, None)
        super()._cleanup_remote_engine(engine_id, log_eviction=log_eviction)
