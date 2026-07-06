# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Worker-local executor for dynamic KV materialization commands.

Owns:
- Queueing scheduler-issued materialization commands inside the model-runner process.
- Building constrained materializer contexts from worker request state.
- Returning typed success/failure results without mutating scheduler-owned layout.

Does not own:
- Policy decisions or layout commits.
- Algorithm-specific compression implementations.

Key contracts:
- One active materialization job per worker in the first implementation.
- Plugins see source token IDs and a target writer, not KVCacheManager internals.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import torch

from vllm.v1.kv_layout.interfaces import (
    KVMaterializationContext,
    KVMaterializationJob,
    KVMaterializationPerformanceStats,
    KVMaterializationResult,
    KVRuntimeMemorySnapshot,
    KVWorkerMaterializer,
)
from vllm.v1.kv_layout.registry import KVLayoutRegistry
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.v1.worker.kv_block_writer import KVCacheBlockWriter


@dataclass(slots=True)
class _ActiveJob:
    job: KVMaterializationJob
    writer: KVCacheBlockWriter | None
    future: Future[KVMaterializationResult]


class KVWorkerMaterializationExecutor:
    def __init__(
        self,
        *,
        kv_caches: Sequence[torch.Tensor],
        block_size: int,
        device: torch.device,
        model_name: str | None,
        target_model: object | None,
    ) -> None:
        self._kv_caches = tuple(kv_caches)
        self._block_size = int(block_size)
        self._device = device
        self._model_name = model_name
        self._target_model = target_model
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vllm-kv-materializer"
        )
        self._queue: deque[KVMaterializationJob] = deque()
        self._active: _ActiveJob | None = None
        self._materializers: dict[str, KVWorkerMaterializer] = {}

    def submit_commands(
        self,
        commands: Sequence[KVMaterializationJob],
        requests: Mapping[str, CachedRequestState],
    ) -> tuple[KVMaterializationResult, ...]:
        immediate_results: list[KVMaterializationResult] = []
        for command in commands:
            if command.request_id not in requests:
                immediate_results.append(
                    KVMaterializationResult(
                        job_id=command.job_id,
                        request_id=command.request_id,
                        status="failed",
                        error=(
                            "worker has no cached request state for KV "
                            f"materialization request {command.request_id!r}"
                        ),
                    )
                )
                continue
            self._queue.append(command)
        self._start_next_if_idle(requests)
        return tuple(immediate_results)

    def poll(
        self,
        requests: Mapping[str, CachedRequestState],
    ) -> tuple[KVMaterializationResult, ...]:
        results: list[KVMaterializationResult] = []
        active = self._active
        if active is not None and active.future.done():
            try:
                results.append(active.future.result())
            except Exception as exc:  # pragma: no cover - defensive future wrapper
                results.append(
                    KVMaterializationResult(
                        job_id=active.job.job_id,
                        request_id=active.job.request_id,
                        status="failed",
                        error=f"worker materialization future failed: {exc}",
                    )
                )
            self._active = None
            self._start_next_if_idle(requests)
        return tuple(results)

    def cleanup_request(self, request_id: str) -> None:
        retained: deque[KVMaterializationJob] = deque()
        while self._queue:
            job = self._queue.popleft()
            if job.request_id != request_id:
                retained.append(job)
        self._queue = retained

        active = self._active
        if active is not None and active.job.request_id == request_id:
            if active.writer is not None:
                active.writer.cancel()
            active.future.cancel()

        for materializer in self._materializers.values():
            materializer.cleanup_request(request_id)

    def _start_next_if_idle(self, requests: Mapping[str, CachedRequestState]) -> None:
        if self._active is not None:
            return
        while self._queue:
            job = self._queue.popleft()
            request = requests.get(job.request_id)
            if request is None:
                continue
            writer: KVCacheBlockWriter | None = None
            try:
                writer = KVCacheBlockWriter(
                    kv_caches=self._kv_caches,
                    target_spans=job.target_spans,
                    block_size=self._block_size,
                )
                materializer = self._get_materializer(job.producer_name)
                if not materializer.supports(job, writer.geometry):
                    self._active = _ActiveJob(
                        job=job,
                        writer=writer,
                        future=_failed_future(
                            job,
                            (
                                f"KV worker materializer {materializer.name!r} does "
                                f"not support job {job.job_id}"
                            ),
                        ),
                    )
                    return
                source_token_ids = _slice_source_token_ids(request, job)
                memory_before = _snapshot_memory(self._device)
                context = KVMaterializationContext(
                    job=job,
                    source_token_ids=source_token_ids,
                    target_writer=writer,
                    cache_geometry=writer.geometry,
                    model_name=self._model_name,
                    device=str(self._device),
                    dtype=writer.geometry.dtype,
                    materializer_args=job.producer_args,
                    memory_before=memory_before,
                    target_model=self._target_model,
                )
                future = self._executor.submit(
                    self._materialize_one, materializer, context, writer, memory_before
                )
            except Exception as exc:
                if writer is not None:
                    writer.cancel()
                future = _failed_future(
                    job, f"worker materialization setup failed: {exc}"
                )
            self._active = _ActiveJob(job=job, writer=writer, future=future)
            return

    def _get_materializer(self, name: str) -> KVWorkerMaterializer:
        materializer = self._materializers.get(name)
        if materializer is not None:
            return materializer
        materializer = KVLayoutRegistry.get_worker_materializer(name)
        self._materializers[name] = materializer
        return materializer

    def _materialize_one(
        self,
        materializer: KVWorkerMaterializer,
        context: KVMaterializationContext,
        writer: KVCacheBlockWriter,
        memory_before: KVRuntimeMemorySnapshot,
    ) -> KVMaterializationResult:
        start_s = time.monotonic()
        try:
            with torch.inference_mode():
                metadata = materializer.materialize(context) or {}
                writer.ensure_written()
            completed_s = time.monotonic()
            total_ms = max(0.0, (completed_s - start_s) * 1000.0)
            tps = None
            if total_ms > 0:
                tps = context.source_span.length / (total_ms / 1000.0)
            return KVMaterializationResult(
                job_id=context.job_id,
                request_id=context.request_id,
                status="success",
                producer_metadata=dict(metadata),
                performance_stats=KVMaterializationPerformanceStats(
                    queue_wait_ms=max(
                        0.0, (start_s - context.job.trigger_time_s) * 1000.0
                    ),
                    materialize_ms=total_ms,
                    write_ms=writer.write_time_ms,
                    total_worker_ms=total_ms,
                    tokens_per_second=tps,
                ),
                memory_before=memory_before,
                memory_after=_snapshot_memory(self._device),
                completed_time_s=completed_s,
            )
        except Exception as exc:
            return KVMaterializationResult(
                job_id=context.job_id,
                request_id=context.request_id,
                status="failed",
                error=str(exc),
                performance_stats=KVMaterializationPerformanceStats(
                    total_worker_ms=max(0.0, (time.monotonic() - start_s) * 1000.0),
                    write_ms=writer.write_time_ms,
                ),
                memory_before=memory_before,
                memory_after=_snapshot_memory(self._device),
            )


def _failed_future(
    job: KVMaterializationJob, error: str
) -> Future[KVMaterializationResult]:
    future: Future[KVMaterializationResult] = Future()
    future.set_result(
        KVMaterializationResult(
            job_id=job.job_id,
            request_id=job.request_id,
            status="failed",
            error=error,
        )
    )
    return future


def _slice_source_token_ids(
    request: CachedRequestState, job: KVMaterializationJob
) -> tuple[int, ...]:
    if job.source_span.end > request.num_tokens:
        raise ValueError(
            "KV materialization source span exceeds worker transcript length: "
            f"span={job.source_span}, num_tokens={request.num_tokens}"
        )
    token_ids = tuple(
        int(request.get_token_id(idx))
        for idx in range(job.source_span.start, job.source_span.end)
    )
    if any(token_id < 0 for token_id in token_ids):
        raise ValueError(
            "KV materialization source token IDs are unavailable for span "
            f"{job.source_span}"
        )
    return token_ids


def _snapshot_memory(device: torch.device) -> KVRuntimeMemorySnapshot:
    if device.type == "cuda" and torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        return KVRuntimeMemorySnapshot(
            device=str(device),
            cuda_memory_allocated_bytes=int(torch.cuda.memory_allocated(device)),
            cuda_memory_reserved_bytes=int(torch.cuda.memory_reserved(device)),
            cuda_memory_free_bytes=int(free_bytes),
            cuda_memory_total_bytes=int(total_bytes),
        )
    return KVRuntimeMemorySnapshot(device=str(device))
