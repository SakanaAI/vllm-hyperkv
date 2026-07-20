# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Typed contracts shared by dynamic KV layout policies, managers, workers, and tests.

Owns:
- Data-only request/layout/materialization contracts.
- Worker materializer and target-writer protocol boundaries.
- Small validation helpers for logical spans and block-granular plans.

Does not own:
- Concrete policy decisions.
- KV block allocation or worker-side tensor mutation implementations.

Key contracts:
- Logical spans use full transcript token positions.
- Physical spans contain vLLM KV-cache block IDs that core already owns.
- Plugins return typed plans/jobs/results and write only through target writers;
  they do not mutate cache-manager internals.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

if TYPE_CHECKING:
    import torch

KVSegmentKind = Literal["raw", "materialized", "external"]
KVModelPositionMode = Literal["logical_original", "explicit"]
KVMaterializationStatus = Literal["pending", "success", "failed", "cancelled"]
KVTailRefreshMode = Literal["none", "required"]
KVTailKVPolicy = Literal["none", "refresh", "preserve"]
KVPendingOutputMode = Literal[
    "passthrough", "retain", "resample_after_refresh", "continue_until_commit"
]
KVPreemptionMode = Literal["recompute", "fail"]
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
    """Request-local policy view for one dynamic-KV decision.

    ``token_ids`` may be a borrowed request-owned sequence. Policies may read
    indices below ``computed_token_count`` during the current call only; they
    must not mutate the sequence or retain it after returning a decision. For a
    single request, vLLM decode token history is append-only across policy calls;
    owners that rewrite an existing prefix must reset request-local policy state.
    """

    request_id: str
    prompt_token_count: int
    computed_token_count: int
    block_size: int
    layout_epoch: int
    retained_logical_blocks: tuple[int, ...]
    visible_token_count: int
    token_ids: Sequence[int] = ()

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
    tail_refresh_mode: KVTailRefreshMode = "none"

    def __post_init__(self) -> None:
        if self.source_span.length <= 0:
            raise ValueError("source_span must be non-empty")
        if self.target_token_count <= 0:
            raise ValueError("target_token_count must be positive")
        if not self.producer_name:
            raise ValueError("producer_name must be non-empty")
        if self.tail_refresh_mode == "required" and self.commit_mode != "barrier":
            raise ValueError(
                "required tail refresh is supported only with barrier commit"
            )


KVPolicyDecision: TypeAlias = KVRetentionPlan | KVMaterializationIntent


@dataclass(frozen=True, slots=True)
class KVTailRefreshPlan:
    """Request-local replay span for refreshing retained raw K/V in-place."""

    logical_span: LogicalTokenSpan
    kv_slot_span: LogicalTokenSpan
    block_ids_by_group: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if self.logical_span.length != self.kv_slot_span.length:
            raise ValueError("tail refresh logical and KV slot spans must match")
        if any(
            block_id < 0
            for group_block_ids in self.block_ids_by_group
            for block_id in group_block_ids
        ):
            raise ValueError("tail refresh block IDs must be non-negative")

    @property
    def token_count(self) -> int:
        return self.logical_span.length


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
    request_instance_id: int = 0
    retained_tail_span: LogicalTokenSpan | None = None
    tail_refresh_mode: KVTailRefreshMode = "none"
    tail_kv_policy: KVTailKVPolicy = "none"
    policy_variant: str = "default"
    pending_output_mode: KVPendingOutputMode = "passthrough"
    max_compression_lag_tokens: int | None = None
    preemption_mode: KVPreemptionMode = "recompute"
    preemption_error_code: str | None = None
    tail_refresh_plan: KVTailRefreshPlan | None = None
    boundary_candidate: object | None = None
    cohort_id: int = 0
    cohort_size: int = 1
    queue_depth: int = 0
    scheduler_trigger_ms: float | None = None
    trigger_time_s: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if not self.job_id:
            raise ValueError("job_id must be non-empty")
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.request_instance_id < 0:
            raise ValueError("request_instance_id must be non-negative")
        if self.cohort_id < 0:
            raise ValueError("cohort_id must be non-negative")
        if self.cohort_size <= 0:
            raise ValueError("cohort_size must be positive")
        if self.queue_depth < 0:
            raise ValueError("queue_depth must be non-negative")
        if self.max_compression_lag_tokens is not None and (
            self.max_compression_lag_tokens <= 0
        ):
            raise ValueError(
                "max_compression_lag_tokens must be positive when provided"
            )


KVMaterializationCommand: TypeAlias = KVMaterializationJob


@dataclass(frozen=True, slots=True)
class KVRuntimeMemorySnapshot:
    """Best-effort runtime memory snapshot carried with materialization results."""

    device: str
    cuda_memory_allocated_bytes: int | None = None
    cuda_memory_reserved_bytes: int | None = None
    cuda_memory_free_bytes: int | None = None
    cuda_memory_total_bytes: int | None = None
    reusable_kv_blocks: int | None = None
    reserved_target_blocks: int | None = None
    timestamp_s: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, slots=True)
class KVMaterializationPerformanceStats:
    queue_wait_ms: float | None = None
    materialize_ms: float | None = None
    tail_refresh_ms: float | None = None
    write_ms: float | None = None
    total_worker_ms: float | None = None
    tokens_per_second: float | None = None


@dataclass(frozen=True, slots=True)
class KVMaterializationResult:
    job_id: str
    request_id: str
    status: KVMaterializationStatus
    error: str | None = None
    producer_metadata: Mapping[str, object] = field(default_factory=dict)
    performance_stats: KVMaterializationPerformanceStats | None = None
    memory_before: KVRuntimeMemorySnapshot | None = None
    memory_after: KVRuntimeMemorySnapshot | None = None
    completed_time_s: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.status == "failed" and not self.error:
            raise ValueError("failed materialization results require an error")


@dataclass(frozen=True, slots=True)
class KVCacheGeometry:
    kv_cache_group_count: int
    layer_count: int
    block_size: int
    num_kv_heads: int
    head_size: int
    dtype: str
    device: str
    cache_layout: Literal["kv_first", "block_first"]

    def __post_init__(self) -> None:
        if self.kv_cache_group_count <= 0:
            raise ValueError("kv_cache_group_count must be positive")
        if self.layer_count <= 0:
            raise ValueError("layer_count must be positive")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive")
        if self.head_size <= 0:
            raise ValueError("head_size must be positive")


class KVTargetBlockWriter(Protocol):
    """Constrained worker-side writer for scheduler-reserved target blocks."""

    @property
    def geometry(self) -> KVCacheGeometry: ...

    @property
    def target_spans(self) -> tuple[PhysicalKVSpan, ...]: ...

    @property
    def target_token_count(self) -> int: ...

    @property
    def write_time_ms(self) -> float: ...

    def write_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        layer_indices: Sequence[int] | None = None,
    ) -> None: ...

    def write_layer_tensors(
        self,
        keys: Sequence[torch.Tensor],
        values: Sequence[torch.Tensor],
        *,
        layer_indices: Sequence[int] | None = None,
    ) -> None: ...

    def cancel(self) -> None: ...


@dataclass(slots=True)
class KVMaterializationContext:
    job: KVMaterializationJob
    source_token_ids: tuple[int, ...]
    target_writer: KVTargetBlockWriter
    cache_geometry: KVCacheGeometry
    model_name: str | None
    device: str
    dtype: str
    materializer_args: Mapping[str, object]
    memory_before: KVRuntimeMemorySnapshot | None = None
    target_model: object | None = None

    @property
    def job_id(self) -> str:
        return self.job.job_id

    @property
    def request_id(self) -> str:
        return self.job.request_id

    @property
    def request_instance_id(self) -> int:
        return self.job.request_instance_id

    @property
    def source_span(self) -> LogicalTokenSpan:
        return self.job.source_span

    @property
    def target_token_count(self) -> int:
        return self.job.target_token_count


class KVWorkerMaterializer(Protocol):
    name: str

    def supports(
        self,
        job: KVMaterializationJob,
        geometry: KVCacheGeometry,
    ) -> bool: ...

    def materialize(
        self,
        context: KVMaterializationContext,
    ) -> Mapping[str, object] | None: ...

    def cancel(self, job_ids: Collection[str]) -> None: ...

    def cleanup_request(self, request_id: str) -> None: ...


class KVTailRefreshRunner(Protocol):
    """Worker/model-runner callback that refreshes raw tail K/V in-place."""

    def refresh_tail_kv(
        self,
        job: KVMaterializationJob,
        request: object,
    ) -> Mapping[str, object] | None: ...


class KVMaterializationResultRecorder(Protocol):
    """Optional materializer hook invoked after final success/failure result."""

    def record_materialization_result(
        self,
        context: KVMaterializationContext,
        result: KVMaterializationResult,
    ) -> None: ...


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
    queue_wait_ms: float | None = None
    materialize_ms: float | None = None
    tail_refresh_ms: float | None = None
    write_ms: float | None = None
    total_worker_ms: float | None = None
    worker_tokens_per_second: float | None = None
    tail_generation_token_count: int = 0
    tail_schedule_ms: float | None = None
    tail_overlap_window_ms: float | None = None
    commit_lag_tokens: int | None = None
    error: str | None = None


class KVSegmentProducer(Protocol):
    """Legacy scheduler-side producer kept for phase-1 compatibility tests."""

    name: str

    def supports(
        self,
        job: KVMaterializationJob,
    ) -> bool: ...

    def submit(
        self,
        jobs: Sequence[KVMaterializationJob],
    ) -> Sequence[str]: ...

    def poll(self) -> Sequence[KVMaterializationResult]: ...

    def cancel(self, job_ids: Collection[str]) -> None: ...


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
