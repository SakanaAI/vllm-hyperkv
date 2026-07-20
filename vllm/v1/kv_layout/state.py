# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Mutable per-request/job state for experimental dynamic KV layout.

Key contracts:
- State objects are owned by `DynamicKVLayoutManager`; policies/producers receive
  typed contexts and jobs, not mutable request state.
- Logical block mappings point at raw visible KV blocks only. Materialized
  segments are tracked separately by the manager's committed layout.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.v1.kv_layout.config import KVMemoryConfig
from vllm.v1.kv_layout.interfaces import (
    KVJobLifecycleState,
    KVLayoutStats,
    KVMaterializationEvent,
    KVMaterializationJob,
    KVPolicyContext,
    KVVisibleSegment,
)
from vllm.v1.kv_layout.layout import VirtualBlockTable
from vllm.v1.kv_layout.policies import CachePolicy

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock


@dataclass(slots=True)
class KVMaterializationJobState:
    job: KVMaterializationJob
    source_logical_blocks: tuple[int, ...]
    source_blocks_by_group: tuple[tuple[KVCacheBlock, ...], ...]
    target_blocks_by_group: tuple[tuple[KVCacheBlock, ...], ...]
    use_worker_materializer: bool = False
    worker_dispatched: bool = False
    lifecycle_state: KVJobLifecycleState = "raw_leased_compressing"
    source_lease_released: bool = False
    target_released: bool = False
    tail_generation_token_count: int = 0
    tail_generation_start_s: float | None = None
    tail_generation_end_s: float | None = None

    @property
    def target_block_count(self) -> int:
        return sum(len(group) for group in self.target_blocks_by_group)


@dataclass(slots=True)
class DynamicKVRequestState:
    request_id: str
    config: KVMemoryConfig
    policy: CachePolicy
    prompt_token_count: int
    block_size: int
    layout: VirtualBlockTable
    layout_epoch: int = 0
    visible_token_count: int = 0
    retained_logical_blocks: tuple[int, ...] = ()
    logical_block_to_blocks: dict[int, tuple[KVCacheBlock, ...]] = field(
        default_factory=dict
    )
    visible_blocks_by_group: tuple[list[KVCacheBlock], ...] = ()
    materialized_segments: tuple[KVVisibleSegment, ...] = ()
    active_job_ids: set[str] = field(default_factory=set)
    pending_worker_update: bool = False
    stats: KVLayoutStats | None = None
    events: list[KVMaterializationEvent] = field(default_factory=list)

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def make_context(
        self, computed_token_count: int, token_ids: Sequence[int] = ()
    ) -> KVPolicyContext:
        return KVPolicyContext(
            request_id=self.request_id,
            prompt_token_count=self.prompt_token_count,
            computed_token_count=computed_token_count,
            block_size=self.block_size,
            layout_epoch=self.layout_epoch,
            retained_logical_blocks=tuple(
                block
                for block in self.retained_logical_blocks
                if block in self.logical_block_to_blocks
            ),
            visible_token_count=self.visible_token_count,
            token_ids=token_ids,
        )

    def retained_blocks_by_group(
        self, retained_logical_blocks: tuple[int, ...]
    ) -> tuple[list[KVCacheBlock], ...]:
        if not retained_logical_blocks:
            if self.visible_blocks_by_group:
                return tuple([] for _ in range(len(self.visible_blocks_by_group)))
            first_mapping = next(iter(self.logical_block_to_blocks.values()), ())
            return tuple([] for _ in range(len(first_mapping)))

        blocks_by_group = self.raw_blocks_for_logical_blocks(retained_logical_blocks)
        return tuple(list(group) for group in blocks_by_group)

    def raw_blocks_for_logical_blocks(
        self, logical_blocks: tuple[int, ...]
    ) -> tuple[tuple[KVCacheBlock, ...], ...]:
        first = self.logical_block_to_blocks[logical_blocks[0]]
        by_group: list[list[KVCacheBlock]] = [[] for _ in range(len(first))]
        for logical_block in logical_blocks:
            try:
                blocks = self.logical_block_to_blocks[logical_block]
            except KeyError as exc:
                raise ValueError(
                    f"Cannot reference logical block {logical_block}: "
                    "block is absent from the raw visible layout"
                ) from exc
            if len(blocks) != len(by_group):
                raise ValueError("Inconsistent KV cache group count in block mapping")
            for group_id, block in enumerate(blocks):
                by_group[group_id].append(block)
        return tuple(tuple(group) for group in by_group)
