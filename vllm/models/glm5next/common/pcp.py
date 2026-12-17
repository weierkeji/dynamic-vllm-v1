# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from typing import Any

import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.utils import AttentionGroup


def get_layer_pcp(layer_name: str) -> PCPManager | None:
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, dict):
        return getattr(metadata.get(layer_name), "pcp_manager", None)
    return None


class Glm5NextModelState(MambaHybridModelState):
    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        if (pcp := input_batch.pcp_manager) is not None:
            input_batch = pcp.global_batch
            block_tables, _ = pcp.global_attn_inputs()
        super().preprocess_state(
            input_batch, block_tables, kv_cache_config, num_computed_tokens
        )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        pcp = input_batch.pcp_manager
        if pcp is None:
            return super().prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture,
                ubatch_idx,
                model_specific_attn_metadata,
            )

        # MLA consumes the local V-shaped chunks. KDA and K-pool must see
        # adjacent tokens from the same request, including across chunk steps.
        local_groups = []
        global_groups = []
        for groups in attn_groups:
            local = []
            ordered = []
            for group in groups:
                spec = group.kv_cache_spec
                if isinstance(spec, MLAAttentionSpec) and (
                    spec.cache_role is SparseCacheRole.SPARSE
                ):
                    local.append(group)
                else:
                    ordered.append(group)
            local_groups.append(local)
            global_groups.append(ordered)
        local_metadata = DefaultModelState.prepare_attn(
            self,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            local_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
        )
        batch = pcp.global_batch
        if pcp.dcp_world_size > 1:
            batch = replace(
                batch,
                dcp_local_seq_lens=get_dcp_local_seq_lens(
                    batch.seq_lens, pcp.dcp_world_size, pcp.dcp_rank, pcp.cp_interleave
                ),
            )
        tables, slots = pcp.global_attn_inputs()
        global_metadata = super().prepare_attn(
            batch,
            cudagraph_mode,
            tables,
            slots,
            global_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
        )
        for metadata in global_metadata.values():
            metadata.pcp_manager = pcp
        return local_metadata | global_metadata
