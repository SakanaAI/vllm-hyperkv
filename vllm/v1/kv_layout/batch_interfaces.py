# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small worker-batch boundary for dynamic KV materializers.

This rebuild branch keeps batching as a typed plugin seam without pulling in the
larger queued-batch runtime. The single-job executor can ignore these contracts,
while HyperKV unit tests and plugins can still share one stable batched context.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch

from vllm.v1.kv_layout.interfaces import (
    KVCacheGeometry,
    KVMaterializationJob,
    KVRuntimeMemorySnapshot,
)


def _require_nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _require_optional_ms(value: float | None, name: str) -> None:
    if value is not None and (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(f"{name} must be finite and non-negative when set")


@dataclass(frozen=True, slots=True)
class KVMaterializationBatchItem:
    """One scheduler-owned materialization row after source-token validation."""

    job: KVMaterializationJob
    source_token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.source_token_ids) != self.job.source_span.length:
            raise ValueError(
                "source_token_ids length must exactly match the job source span"
            )
        if any(
            type(token_id) is not int or token_id < 0
            for token_id in self.source_token_ids
        ):
            raise ValueError("source_token_ids must contain non-negative integers")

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
    def target_token_count(self) -> int:
        return self.job.target_token_count

    @property
    def materializer_args(self) -> Mapping[str, object]:
        return self.job.producer_args


class KVBatchedTargetBlockWriter(Protocol):
    """Constrained scatter boundary for one compatible request batch."""

    @property
    def geometry(self) -> KVCacheGeometry: ...

    @property
    def sequence_ids(self) -> tuple[int, ...]: ...

    @property
    def sequence_ids_tensor(self) -> torch.Tensor: ...

    @property
    def target_token_count(self) -> int: ...

    @property
    def batch_size(self) -> int: ...

    @property
    def write_time_ms(self) -> float: ...

    def write_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        sequence_ids: torch.Tensor,
        cache_ids: torch.Tensor,
        layer_indices: Sequence[int],
    ) -> None: ...

    def cancel(self) -> None: ...


@dataclass(frozen=True, slots=True)
class KVMaterializationItemOutput:
    """Producer metadata for one row of a launched batch."""

    job_id: str
    request_id: str
    request_instance_id: int
    producer_metadata: Mapping[str, object] = field(default_factory=dict)
    staged_state_id: str | None = None
    persistent_state_bytes: int | None = None
    applied_control_sha256s: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty(self.job_id, "job_id")
        _require_nonempty(self.request_id, "request_id")
        if self.request_instance_id < 0:
            raise ValueError("request_instance_id must be non-negative")
        if self.staged_state_id is not None:
            _require_nonempty(self.staged_state_id, "staged_state_id")
        if self.persistent_state_bytes is not None and self.persistent_state_bytes <= 0:
            raise ValueError("persistent_state_bytes must be positive when set")


@dataclass(frozen=True, slots=True)
class KVMaterializationBatchPerformanceStats:
    """Shared launch timings and exact throughput denominators."""

    launched_batch_size: int
    source_token_count: int
    target_token_count: int
    source_host_ms: float | None = None
    source_cuda_ms: float | None = None
    cache_hit: bool | None = None
    cache_load_ms: float | None = None
    key_postprocess_ms: float | None = None
    key_postprocess_cuda_ms: float | None = None
    target_writer_enqueue_ms: float | None = None
    scatter_ms: float | None = None
    scatter_cuda_ms: float | None = None

    def __post_init__(self) -> None:
        for value, name in (
            (self.launched_batch_size, "launched_batch_size"),
            (self.source_token_count, "source_token_count"),
            (self.target_token_count, "target_token_count"),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.cache_hit is not None and type(self.cache_hit) is not bool:
            raise ValueError("cache_hit must be a boolean when set")
        for value, name in (
            (self.source_host_ms, "source_host_ms"),
            (self.source_cuda_ms, "source_cuda_ms"),
            (self.cache_load_ms, "cache_load_ms"),
            (self.key_postprocess_ms, "key_postprocess_ms"),
            (self.key_postprocess_cuda_ms, "key_postprocess_cuda_ms"),
            (self.target_writer_enqueue_ms, "target_writer_enqueue_ms"),
            (self.scatter_ms, "scatter_ms"),
            (self.scatter_cuda_ms, "scatter_cuda_ms"),
        ):
            _require_optional_ms(value, name)


@dataclass(frozen=True, slots=True)
class KVMaterializationBatchOutput:
    """Typed result of one producer launch before scheduler settlement."""

    batch_id: str
    compatibility_id: str
    items: tuple[KVMaterializationItemOutput, ...]
    performance_stats: KVMaterializationBatchPerformanceStats
    retained_tensors: tuple[torch.Tensor, ...] = field(
        default=(), repr=False, compare=False
    )

    def __post_init__(self) -> None:
        _require_nonempty(self.batch_id, "batch_id")
        _require_nonempty(self.compatibility_id, "compatibility_id")
        if not self.items:
            raise ValueError("batch output must contain at least one item")
        if len(self.items) != self.performance_stats.launched_batch_size:
            raise ValueError("batch output item count must match launched_batch_size")


@dataclass(slots=True)
class KVMaterializationBatchContext:
    """Complete compatible worker launch with explicit row order."""

    batch_id: str
    compatibility_id: str
    items: tuple[KVMaterializationBatchItem, ...]
    target_writer: KVBatchedTargetBlockWriter
    cache_geometry: KVCacheGeometry
    model_name: str | None
    device: str
    dtype: str
    memory_before: KVRuntimeMemorySnapshot | None = None
    target_model: object | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.batch_id, "batch_id")
        _require_nonempty(self.compatibility_id, "compatibility_id")
        if not self.items:
            raise ValueError("batch context must contain at least one item")
        identities = tuple(item.request_instance_id for item in self.items)
        if len(set(identities)) != len(identities):
            raise ValueError("batch context request instances must be unique")
        if self.target_writer.batch_size != len(self.items):
            raise ValueError("target writer batch size must match context items")
        if self.target_writer.sequence_ids != identities:
            raise ValueError("target writer sequence IDs must match context row order")
        if self.target_writer.geometry != self.cache_geometry:
            raise ValueError("target writer geometry must match batch context geometry")


class KVWorkerBatchMaterializer(Protocol):
    name: str

    def supports_batch(
        self,
        items: Sequence[KVMaterializationBatchItem],
        geometry: KVCacheGeometry,
    ) -> bool: ...

    def prepare_batch(self, context: KVMaterializationBatchContext) -> None: ...

    def materialize_batch(
        self,
        context: KVMaterializationBatchContext,
    ) -> KVMaterializationBatchOutput: ...

    def finish_batch(self, batch_id: str) -> None: ...

    def cancel(self, job_ids: Collection[str]) -> None: ...

    def cleanup_request(
        self, request_id: str, request_instance_id: int | None = None
    ) -> None: ...
