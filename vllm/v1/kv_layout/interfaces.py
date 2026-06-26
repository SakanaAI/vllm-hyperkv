# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Typed contracts shared by dynamic KV layout policies, core managers, and tests.

Owns:
- Data-only request/layout/materialization contracts.
- Small validation helpers for logical spans and block-granular plans.

Does not own:
- Concrete policy decisions.
- KV block allocation or worker-side tensor mutation.

Key contracts:
- Logical spans use full transcript token positions.
- Physical spans contain vLLM KV-cache block IDs that core already owns.
- Plugins return these contracts; they do not mutate cache-manager internals.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeAlias

KVSegmentKind = Literal["raw", "materialized", "external"]
KVModelPositionMode = Literal["logical_original", "explicit"]
KVMaterializationStatus = Literal["pending", "success", "failed", "cancelled"]
KVJobLifecycleState = Literal[
    "raw_active",
    "raw_leased_compressing",
    "materialized_ready",
    "committed",
    "raw_retired",
]


@dataclass(frozen=True, slots=True, order=True)
class LogicalTokenSpan:
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("LogicalTokenSpan.start must be non-negative")
        if self.end < self.start:
            raise ValueError("LogicalTokenSpan.end must be >= start")

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlaps(self, other: LogicalTokenSpan) -> bool:
        return self.start < other.end and other.start < self.end


@dataclass(frozen=True, slots=True)
class PhysicalKVSpan:
    kv_cache_group_id: int
    block_ids: tuple[int, ...]
    token_count: int

    def __post_init__(self) -> None:
        if self.kv_cache_group_id < 0:
            raise ValueError("PhysicalKVSpan.kv_cache_group_id must be non-negative")
        if self.token_count < 0:
            raise ValueError("PhysicalKVSpan.token_count must be non-negative")
        if any(block_id < 0 for block_id in self.block_ids):
            raise ValueError("PhysicalKVSpan.block_ids must be non-negative")


@dataclass(frozen=True, slots=True)
class KVVisibleSegment:
    kind: KVSegmentKind
    logical_span: LogicalTokenSpan
    physical_token_count: int
    physical_spans: tuple[PhysicalKVSpan, ...] = ()
    model_position_mode: KVModelPositionMode = "logical_original"
    explicit_position_ids: tuple[int, ...] | None = None
    producer_name: str | None = None
    producer_metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.physical_token_count < 0:
            raise ValueError("KVVisibleSegment.physical_token_count must be >= 0")
        if (
            self.model_position_mode == "explicit"
            and self.explicit_position_ids is None
        ):
            raise ValueError("explicit_position_ids are required for explicit mode")
        if self.model_position_mode == "logical_original" and (
            self.explicit_position_ids is not None
        ):
            raise ValueError(
                "explicit_position_ids must be unset for logical_original mode"
            )


@dataclass(frozen=True, slots=True)
class KVPolicyContext:
    request_id: str
    prompt_token_count: int
    computed_token_count: int
    block_size: int
    layout_epoch: int
    retained_logical_blocks: tuple[int, ...]
    visible_token_count: int

    @property
    def computed_generated_tokens(self) -> int:
        return max(0, self.computed_token_count - self.prompt_token_count)


@dataclass(frozen=True, slots=True)
class KVRetentionPlan:
    request_id: str
    base_epoch: int
    retained_logical_blocks: tuple[int, ...]
    visible_segments: tuple[KVVisibleSegment, ...]
    visible_token_count: int
    evicted_token_count: int
    reason: str
    rounded_token_count: int = 0

    def __post_init__(self) -> None:
        if self.visible_token_count < 0:
            raise ValueError("visible_token_count must be non-negative")
        if self.evicted_token_count < 0:
            raise ValueError("evicted_token_count must be non-negative")
        if self.rounded_token_count < 0:
            raise ValueError("rounded_token_count must be non-negative")
        if (
            tuple(sorted(set(self.retained_logical_blocks)))
            != self.retained_logical_blocks
        ):
            raise ValueError("retained_logical_blocks must be sorted and unique")


@dataclass(frozen=True, slots=True)
class KVMaterializationIntent:
    request_id: str
    base_epoch: int
    source_span: LogicalTokenSpan
    target_token_count: int
    producer_name: str
    commit_mode: Literal["barrier", "overlap"]
    reason: str
    producer_args: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_span.length <= 0:
            raise ValueError("source_span must be non-empty")
        if self.target_token_count <= 0:
            raise ValueError("target_token_count must be positive")
        if not self.producer_name:
            raise ValueError("producer_name must be non-empty")


KVPolicyDecision: TypeAlias = KVRetentionPlan | KVMaterializationIntent


@dataclass(frozen=True, slots=True)
class KVMaterializationJob:
    job_id: str
    request_id: str
    base_epoch: int
    source_span: LogicalTokenSpan
    source_spans: tuple[PhysicalKVSpan, ...]
    target_spans: tuple[PhysicalKVSpan, ...]
    target_token_count: int
    producer_name: str
    producer_args: Mapping[str, object]
    commit_mode: Literal["barrier", "overlap"]
    trigger_token_index: int
    trigger_time_s: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, slots=True)
class KVMaterializationResult:
    job_id: str
    request_id: str
    status: KVMaterializationStatus
    error: str | None = None
    producer_metadata: Mapping[str, object] = field(default_factory=dict)
    completed_time_s: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.status == "failed" and not self.error:
            raise ValueError("failed materialization results require an error")


@dataclass(frozen=True, slots=True)
class KVLayoutUpdate:
    request_id: str
    epoch: int
    block_ids_by_group: tuple[tuple[int, ...], ...]
    physical_token_count: int
    logical_token_count: int
    model_position_mode: KVModelPositionMode = "logical_original"
    explicit_position_ids: tuple[int, ...] | None = None


@dataclass(slots=True)
class KVLayoutStats:
    policy_name: str
    layout_epoch: int = 0
    retained_raw_tokens: int = 0
    materialized_tokens: int = 0
    evicted_tokens: int = 0
    layout_commits: int = 0
    failed_materialization_jobs: int = 0
    cancelled_materialization_jobs: int = 0
    current_compression_lag_tokens: int = 0
    max_compression_lag_tokens: int = 0
    source_block_count: int = 0
    target_block_count: int = 0


@dataclass(frozen=True, slots=True)
class KVMaterializationEvent:
    job_id: str
    request_id: str
    producer_name: str
    source_span: LogicalTokenSpan
    target_token_count: int
    trigger_token_index: int
    commit_token_index: int | None
    latency_ms: float | None
    status: KVMaterializationStatus
    lifecycle_state: KVJobLifecycleState
    error: str | None = None


class KVSegmentProducer(Protocol):
    name: str

    def supports(
        self,
        job: KVMaterializationJob,
    ) -> bool:
        ...

    def submit(
        self,
        jobs: Sequence[KVMaterializationJob],
    ) -> Sequence[str]:
        ...

    def poll(self) -> Sequence[KVMaterializationResult]:
        ...

    def cancel(self, job_ids: Collection[str]) -> None:
        ...


@dataclass(frozen=True, slots=True)
class KVBackpressureDecision:
    should_block: bool
    should_fail: bool
    reason: str | None = None
    active_job_id: str | None = None
    compression_lag_tokens: int = 0

    @classmethod
    def none(cls) -> KVBackpressureDecision:
        return cls(should_block=False, should_fail=False)


@dataclass(frozen=True, slots=True)
class KVBlockSelection:
    logical_block_indices: tuple[int, ...]
    visible_token_count: int
    rounded_token_count: int
