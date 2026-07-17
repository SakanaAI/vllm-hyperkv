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
- One active materialization launch per worker: either one job or one compatible
  batch of jobs.
- Plugins see source token IDs and target writers, not KVCacheManager internals.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace

import torch

from vllm.logger import init_logger
from vllm.v1.kv_layout.batch_interfaces import (
    KVMaterializationBatchContext,
    KVMaterializationBatchItem,
    KVMaterializationBatchOutput,
)
from vllm.v1.kv_layout.interfaces import (
    KVCacheGeometry,
    KVMaterializationContext,
    KVMaterializationJob,
    KVMaterializationPerformanceStats,
    KVMaterializationResult,
    KVRuntimeMemorySnapshot,
    KVTailRefreshRunner,
    KVWorkerMaterializer,
)
from vllm.v1.kv_layout.registry import KVLayoutRegistry
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.v1.worker.kv_block_writer import KVCacheBlockWriter

logger = init_logger(__name__)


@dataclass(slots=True)
class _PreparedJob:
    job: KVMaterializationJob
    materializer: KVWorkerMaterializer
    writer: KVCacheBlockWriter
    source_token_ids: tuple[int, ...]
    memory_before: KVRuntimeMemorySnapshot


@dataclass(slots=True)
class _ActiveJob:
    job: KVMaterializationJob
    materializer: KVWorkerMaterializer | None
    context: KVMaterializationContext | None
    writer: KVCacheBlockWriter | None
    future: Future[KVMaterializationResult]


@dataclass(slots=True)
class _ActiveBatch:
    jobs: tuple[KVMaterializationJob, ...]
    materializer: KVWorkerMaterializer | None
    context: KVMaterializationBatchContext | None
    writer: KVBatchedCacheBlockWriter | None
    future: Future[tuple[KVMaterializationResult, ...]]


class KVWorkerMaterializationExecutor:
    def __init__(
        self,
        *,
        kv_caches: Sequence[torch.Tensor],
        block_size: int,
        device: torch.device,
        model_name: str | None,
        target_model: object | None,
        tail_refresh_runner: KVTailRefreshRunner | None = None,
    ) -> None:
        self._kv_caches = tuple(kv_caches)
        self._block_size = int(block_size)
        self._device = device
        self._model_name = model_name
        self._target_model = target_model
        self._tail_refresh_runner = tail_refresh_runner
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vllm-kv-materializer"
        )
        self._queue: deque[KVMaterializationJob] = deque()
        self._active: _ActiveJob | _ActiveBatch | None = None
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
        active = self._active
        if active is None or not active.future.done():
            return ()

        if isinstance(active, _ActiveJob):
            try:
                result = active.future.result()
            except Exception as exc:  # pragma: no cover - defensive future wrapper
                result = KVMaterializationResult(
                    job_id=active.job.job_id,
                    request_id=active.job.request_id,
                    status="failed",
                    error=f"worker materialization future failed: {exc}",
                )
            results = (self._finalize_completed_result(active, result, requests),)
        else:
            try:
                results = active.future.result()
            except Exception as exc:  # pragma: no cover - defensive future wrapper
                results = tuple(
                    KVMaterializationResult(
                        job_id=job.job_id,
                        request_id=job.request_id,
                        status="failed",
                        error=f"worker materialization batch future failed: {exc}",
                    )
                    for job in active.jobs
                )

        self._active = None
        self._start_next_if_idle(requests)
        return tuple(results)

    def request_ids_with_pending_work(self) -> frozenset[str]:
        """Requests that must stay resident while materialization can run."""

        request_ids = {job.request_id for job in self._queue}
        active = self._active
        if isinstance(active, _ActiveJob):
            request_ids.add(active.job.request_id)
        elif isinstance(active, _ActiveBatch):
            request_ids.update(job.request_id for job in active.jobs)
        return frozenset(request_ids)

    def cleanup_request(self, request_id: str) -> None:
        retained: deque[KVMaterializationJob] = deque()
        while self._queue:
            job = self._queue.popleft()
            if job.request_id != request_id:
                retained.append(job)
        self._queue = retained

        active = self._active
        if isinstance(active, _ActiveJob) and active.job.request_id == request_id:
            if active.writer is not None:
                active.writer.cancel()
            active.future.cancel()
        elif isinstance(active, _ActiveBatch) and any(
            job.request_id == request_id for job in active.jobs
        ):
            # One stale row can write into target blocks the scheduler has
            # already reclaimed. Cancel the whole batch rather than attempting
            # partial row cancellation behind the materializer's back.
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
            prepared = self._prepare_job(job, requests)
            if prepared is None:
                continue
            if isinstance(prepared, _ActiveJob):
                self._active = prepared
                return
            batch = self._start_batch_if_possible(prepared, requests)
            if batch is not None:
                self._active = batch
                return
            self._active = self._start_prepared_single(prepared)
            return

    def _prepare_job(
        self,
        job: KVMaterializationJob,
        requests: Mapping[str, CachedRequestState],
    ) -> _PreparedJob | _ActiveJob | None:
        request = requests.get(job.request_id)
        if request is None:
            return None
        writer: KVCacheBlockWriter | None = None
        materializer: KVWorkerMaterializer | None = None
        try:
            writer = KVCacheBlockWriter(
                kv_caches=self._kv_caches,
                target_spans=job.target_spans,
                block_size=self._block_size,
            )
            materializer = self._get_materializer(job.producer_name)
            if not materializer.supports(job, writer.geometry):
                return _ActiveJob(
                    job=job,
                    materializer=materializer,
                    context=None,
                    writer=writer,
                    future=_failed_future(
                        job,
                        (
                            f"KV worker materializer {materializer.name!r} does "
                            f"not support job {job.job_id}"
                        ),
                    ),
                )
            return _PreparedJob(
                job=job,
                materializer=materializer,
                writer=writer,
                source_token_ids=_slice_source_token_ids(request, job),
                memory_before=_snapshot_memory(self._device),
            )
        except Exception as exc:
            if writer is not None:
                writer.cancel()
            return _ActiveJob(
                job=job,
                materializer=materializer,
                context=None,
                writer=writer,
                future=_failed_future(
                    job, f"worker materialization setup failed: {exc}"
                ),
            )

    def _start_prepared_single(self, prepared: _PreparedJob) -> _ActiveJob:
        job = prepared.job
        context = KVMaterializationContext(
            job=job,
            source_token_ids=prepared.source_token_ids,
            target_writer=prepared.writer,
            cache_geometry=prepared.writer.geometry,
            model_name=self._model_name,
            device=str(self._device),
            dtype=prepared.writer.geometry.dtype,
            materializer_args=job.producer_args,
            memory_before=prepared.memory_before,
            target_model=self._target_model,
        )
        logger.info(
            "Starting KV materialization job %s for request %s "
            "(source_tokens=%d, target_tokens=%d, tail_refresh_tokens=%d)",
            job.job_id,
            job.request_id,
            job.source_span.length,
            job.target_token_count,
            0 if job.tail_refresh_plan is None else job.tail_refresh_plan.token_count,
        )
        if job.tail_refresh_plan is None:
            future = self._executor.submit(
                self._materialize_one,
                prepared.materializer,
                context,
                prepared.writer,
                prepared.memory_before,
            )
        else:
            # Required tail refresh serializes model/GPU use anyway. Run the
            # source materializer on the model-runner thread too so plugins
            # cannot touch CUDA/model state from a background thread immediately
            # before tail replay.
            future: Future[KVMaterializationResult] = Future()
            future.set_result(
                self._materialize_one(
                    prepared.materializer,
                    context,
                    prepared.writer,
                    prepared.memory_before,
                )
            )
        return _ActiveJob(
            job=job,
            materializer=prepared.materializer,
            context=context,
            writer=prepared.writer,
            future=future,
        )

    def _start_batch_if_possible(
        self,
        first: _PreparedJob,
        requests: Mapping[str, CachedRequestState],
    ) -> _ActiveBatch | None:
        if first.job.tail_refresh_plan is not None:
            return None
        supports_batch = getattr(first.materializer, "supports_batch", None)
        materialize_batch = getattr(first.materializer, "materialize_batch", None)
        if not callable(supports_batch) or not callable(materialize_batch):
            return None

        prepared_jobs = [first]
        max_batch_size = _max_batch_size_from_args(first.job.producer_args)
        while len(prepared_jobs) < max_batch_size and self._queue:
            next_job = self._queue[0]
            if not _batch_compatible(first.job, next_job):
                break
            if next_job.request_id not in requests:
                self._queue.popleft()
                continue
            self._queue.popleft()
            prepared = self._prepare_job(next_job, requests)
            if prepared is None:
                continue
            if isinstance(prepared, _ActiveJob):
                # Keep the failed setup in FIFO order; run the current singleton
                # first and retry the failed job on the next poll cycle.
                if prepared.writer is not None:
                    prepared.writer.cancel()
                self._queue.appendleft(next_job)
                break
            prepared_jobs.append(prepared)
        if len(prepared_jobs) < 2:
            return None

        items = tuple(
            KVMaterializationBatchItem(
                job=prepared.job,
                source_token_ids=prepared.source_token_ids,
            )
            for prepared in prepared_jobs
        )
        try:
            writer = KVBatchedCacheBlockWriter(
                writers=tuple(prepared.writer for prepared in prepared_jobs),
                sequence_ids=tuple(
                    prepared.job.request_instance_id for prepared in prepared_jobs
                ),
            )
        except Exception:
            _requeue_prepared_jobs(self._queue, prepared_jobs[1:])
            return None
        if not supports_batch(items, writer.geometry):
            _requeue_prepared_jobs(self._queue, prepared_jobs[1:])
            return None
        batch_id = f"kv-batch:{items[0].job_id}:{len(items)}"
        context = KVMaterializationBatchContext(
            batch_id=batch_id,
            compatibility_id=_batch_compatibility_id(first.job),
            items=items,
            target_writer=writer,
            cache_geometry=writer.geometry,
            model_name=self._model_name,
            device=str(self._device),
            dtype=writer.geometry.dtype,
            memory_before=first.memory_before,
            target_model=self._target_model,
        )
        prepare_batch = getattr(first.materializer, "prepare_batch", None)
        try:
            if callable(prepare_batch):
                prepare_batch(context)
        except Exception as exc:
            writer.cancel()
            return _ActiveBatch(
                jobs=tuple(prepared.job for prepared in prepared_jobs),
                materializer=first.materializer,
                context=context,
                writer=writer,
                future=_failed_batch_future(
                    tuple(prepared.job for prepared in prepared_jobs),
                    f"worker materialization batch setup failed: {exc}",
                ),
            )
        logger.info(
            "Starting KV materialization batch %s (rows=%d, producer=%s)",
            batch_id,
            len(items),
            first.job.producer_name,
        )
        return _ActiveBatch(
            jobs=tuple(prepared.job for prepared in prepared_jobs),
            materializer=first.materializer,
            context=context,
            writer=writer,
            future=self._executor.submit(
                self._materialize_batch,
                first.materializer,
                context,
                writer,
            ),
        )

    def _finalize_completed_result(
        self,
        active: _ActiveJob,
        result: KVMaterializationResult,
        requests: Mapping[str, CachedRequestState],
    ) -> KVMaterializationResult:
        if result.status == "success":
            result = self._refresh_tail_if_needed(active, result, requests)
        return self._record_materialization_result(active, result)

    def _refresh_tail_if_needed(
        self,
        active: _ActiveJob,
        result: KVMaterializationResult,
        requests: Mapping[str, CachedRequestState],
    ) -> KVMaterializationResult:
        plan = active.job.tail_refresh_plan
        if plan is None:
            return result

        metadata = dict(result.producer_metadata)
        if self._tail_refresh_runner is None:
            return _tail_refresh_failed_result(
                result,
                active.job,
                metadata,
                "required KV tail refresh has no worker tail_refresh_runner",
                refresh_ms=0.0,
                memory_after=_snapshot_memory(self._device),
            )
        request = requests.get(active.job.request_id)
        if request is None:
            return _tail_refresh_failed_result(
                result,
                active.job,
                metadata,
                "required KV tail refresh request state is absent on worker",
                refresh_ms=0.0,
                memory_after=_snapshot_memory(self._device),
            )

        logger.info(
            "Refreshing KV tail for materialization job %s "
            "(request=%s, tail_tokens=%d)",
            active.job.job_id,
            active.job.request_id,
            plan.token_count,
        )
        refresh_start_s = time.monotonic()
        try:
            with torch.inference_mode():
                refresh_metadata = (
                    self._tail_refresh_runner.refresh_tail_kv(active.job, request) or {}
                )
        except Exception as exc:
            refresh_ms = max(0.0, (time.monotonic() - refresh_start_s) * 1000.0)
            logger.exception(
                "KV tail refresh failed for materialization job %s",
                active.job.job_id,
            )
            return _tail_refresh_failed_result(
                result,
                active.job,
                metadata,
                f"KV tail refresh failed: {exc}",
                refresh_ms=refresh_ms,
                memory_after=_snapshot_memory(self._device),
            )

        completed_s = time.monotonic()
        refresh_ms = max(0.0, (completed_s - refresh_start_s) * 1000.0)
        metadata.update(dict(refresh_metadata))
        metadata.update(
            _tail_refresh_metadata(
                active.job,
                refresh_ms=refresh_ms,
                completed_tokens=plan.token_count,
            )
        )
        logger.info(
            "Finished KV tail refresh for materialization job %s in %.2f ms",
            active.job.job_id,
            refresh_ms,
        )
        return _tail_refresh_success_result(
            result,
            metadata=metadata,
            refresh_ms=refresh_ms,
            memory_after=_snapshot_memory(self._device),
            completed_time_s=completed_s,
        )

    def _record_materialization_result(
        self,
        active: _ActiveJob,
        result: KVMaterializationResult,
    ) -> KVMaterializationResult:
        recorder = getattr(active.materializer, "record_materialization_result", None)
        if not callable(recorder) or active.context is None:
            return result
        try:
            recorder(active.context, result)
        except Exception as exc:
            error = f"worker materialization result recorder failed: {exc}"
            if result.status == "failed":
                error = f"{result.error}; {error}"
            return KVMaterializationResult(
                job_id=result.job_id,
                request_id=result.request_id,
                status="failed",
                error=error,
                producer_metadata=result.producer_metadata,
                performance_stats=result.performance_stats,
                memory_before=result.memory_before,
                memory_after=_snapshot_memory(self._device),
            )
        return result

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
            logger.info(
                "Finished KV materialization job %s in %.2f ms",
                context.job_id,
                total_ms,
            )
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
            logger.exception("KV materialization job %s failed", context.job_id)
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

    def _materialize_batch(
        self,
        materializer: KVWorkerMaterializer,
        context: KVMaterializationBatchContext,
        writer: KVBatchedCacheBlockWriter,
    ) -> tuple[KVMaterializationResult, ...]:
        start_s = time.monotonic()
        jobs = tuple(item.job for item in context.items)
        try:
            with torch.inference_mode():
                output = materializer.materialize_batch(context)  # type: ignore[attr-defined]
                if not isinstance(output, KVMaterializationBatchOutput):
                    raise ValueError(
                        "worker batch materializer must return "
                        "KVMaterializationBatchOutput"
                    )
                writer.ensure_written()
                finish_batch = getattr(materializer, "finish_batch", None)
                if callable(finish_batch):
                    finish_batch(output.batch_id)
            completed_s = time.monotonic()
            total_ms = max(0.0, (completed_s - start_s) * 1000.0)
            output_by_job = {item.job_id: item for item in output.items}
            results: list[KVMaterializationResult] = []
            for item in context.items:
                row = output_by_job.get(item.job_id)
                if row is None:
                    results.append(
                        KVMaterializationResult(
                            job_id=item.job_id,
                            request_id=item.request_id,
                            status="failed",
                            error="worker batch materializer omitted row output",
                            memory_before=context.memory_before,
                            memory_after=_snapshot_memory(self._device),
                            completed_time_s=completed_s,
                        )
                    )
                    continue
                metadata = dict(row.producer_metadata)
                if row.persistent_state_bytes is not None:
                    metadata["persistent_state_bytes"] = row.persistent_state_bytes
                if row.applied_control_sha256s:
                    metadata["applied_control_sha256s"] = row.applied_control_sha256s
                tps = None
                if total_ms > 0:
                    tps = item.job.source_span.length / (total_ms / 1000.0)
                results.append(
                    KVMaterializationResult(
                        job_id=item.job_id,
                        request_id=item.request_id,
                        status="success",
                        producer_metadata=metadata,
                        performance_stats=KVMaterializationPerformanceStats(
                            queue_wait_ms=max(
                                0.0, (start_s - item.job.trigger_time_s) * 1000.0
                            ),
                            materialize_ms=total_ms,
                            write_ms=writer.write_time_ms,
                            total_worker_ms=total_ms,
                            tokens_per_second=tps,
                        ),
                        memory_before=context.memory_before,
                        memory_after=_snapshot_memory(self._device),
                        completed_time_s=completed_s,
                    )
                )
            logger.info(
                "Finished KV materialization batch %s in %.2f ms",
                context.batch_id,
                total_ms,
            )
            return tuple(results)
        except Exception as exc:
            writer.cancel()
            logger.exception("KV materialization batch %s failed", context.batch_id)
            return tuple(
                KVMaterializationResult(
                    job_id=job.job_id,
                    request_id=job.request_id,
                    status="failed",
                    error=str(exc),
                    performance_stats=KVMaterializationPerformanceStats(
                        total_worker_ms=max(0.0, (time.monotonic() - start_s) * 1000.0),
                        write_ms=writer.write_time_ms,
                    ),
                    memory_before=context.memory_before,
                    memory_after=_snapshot_memory(self._device),
                )
                for job in jobs
            )


class KVBatchedCacheBlockWriter:
    """Batch facade that scatters each row through a single-row block writer."""

    def __init__(
        self,
        *,
        writers: tuple[KVCacheBlockWriter, ...],
        sequence_ids: tuple[int, ...],
    ) -> None:
        if not writers:
            raise ValueError("batched KV writer requires at least one row")
        if len(writers) != len(sequence_ids):
            raise ValueError("batched KV writer sequence ID count mismatch")
        first_geometry = writers[0].geometry
        first_target_tokens = writers[0].target_token_count
        for writer in writers:
            if writer.geometry != first_geometry:
                raise ValueError("batched KV writer rows must share cache geometry")
            if writer.target_token_count != first_target_tokens:
                raise ValueError("batched KV writer rows must share target length")
        self._writers = writers
        self._sequence_ids = sequence_ids
        self._sequence_ids_tensor = torch.tensor(
            sequence_ids,
            dtype=torch.long,
            device=torch.device(first_geometry.device),
        )

    @property
    def geometry(self) -> KVCacheGeometry:
        return self._writers[0].geometry

    @property
    def sequence_ids(self) -> tuple[int, ...]:
        return self._sequence_ids

    @property
    def sequence_ids_tensor(self) -> torch.Tensor:
        return self._sequence_ids_tensor

    @property
    def target_token_count(self) -> int:
        return self._writers[0].target_token_count

    @property
    def batch_size(self) -> int:
        return len(self._writers)

    @property
    def write_time_ms(self) -> float:
        return sum(writer.write_time_ms for writer in self._writers)

    def write_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        sequence_ids: torch.Tensor,
        cache_ids: torch.Tensor,
        layer_indices: Sequence[int],
    ) -> None:
        if (
            tuple(int(item) for item in sequence_ids.detach().cpu().tolist())
            != self._sequence_ids
        ):
            raise ValueError("batched KV writer sequence IDs do not match row order")
        if keys.shape != values.shape:
            raise ValueError("batched KV keys and values must have identical shape")
        if keys.ndim != 5:
            raise ValueError(
                "batched KV tensors must have shape "
                "(batch, layers, heads, tokens, head_dim)"
            )
        if int(keys.shape[0]) != self.batch_size:
            raise ValueError("batched KV tensor batch dimension mismatch")
        if tuple(cache_ids.shape) != (self.batch_size, self.target_token_count):
            raise ValueError("batched KV cache_ids shape mismatch")
        for row, writer in enumerate(self._writers):
            writer.write_kv(
                keys[row],
                values[row],
                layer_indices=layer_indices,
            )

    def ensure_written(self) -> None:
        for writer in self._writers:
            writer.ensure_written()

    def cancel(self) -> None:
        for writer in self._writers:
            writer.cancel()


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


def _failed_batch_future(
    jobs: tuple[KVMaterializationJob, ...], error: str
) -> Future[tuple[KVMaterializationResult, ...]]:
    future: Future[tuple[KVMaterializationResult, ...]] = Future()
    future.set_result(
        tuple(
            KVMaterializationResult(
                job_id=job.job_id,
                request_id=job.request_id,
                status="failed",
                error=error,
            )
            for job in jobs
        )
    )
    return future


def _max_batch_size_from_args(producer_args: Mapping[str, object]) -> int:
    value = producer_args.get("max_batch_size", 1)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 1:
        return 1
    return value


def _batch_compatible(first: KVMaterializationJob, other: KVMaterializationJob) -> bool:
    return (
        first.producer_name == other.producer_name
        and first.producer_args == other.producer_args
        and first.commit_mode == other.commit_mode
        and first.target_token_count == other.target_token_count
        and first.source_span.length == other.source_span.length
        and first.tail_refresh_plan is None
        and other.tail_refresh_plan is None
    )


def _batch_compatibility_id(job: KVMaterializationJob) -> str:
    return ":".join(
        (
            job.producer_name,
            job.commit_mode,
            str(job.target_token_count),
            str(job.source_span.length),
        )
    )


def _requeue_prepared_jobs(
    queue: deque[KVMaterializationJob], prepared_jobs: Sequence[_PreparedJob]
) -> None:
    for prepared in reversed(prepared_jobs):
        prepared.writer.cancel()
        queue.appendleft(prepared.job)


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


def _tail_refresh_metadata(
    job: KVMaterializationJob,
    *,
    refresh_ms: float,
    completed_tokens: int,
) -> dict[str, object]:
    plan = job.tail_refresh_plan
    if plan is None:
        return {}
    requested_tokens = int(plan.token_count)
    completed_tokens = int(completed_tokens)
    values: dict[str, object] = {
        "kv_tail_refresh_enabled": True,
        "kv_tail_refresh_tokens": completed_tokens,
        "kv_tail_refresh_requested_tokens": requested_tokens,
        "kv_tail_refresh_logical_start": int(plan.logical_span.start),
        "kv_tail_refresh_logical_end": int(plan.logical_span.end),
        "kv_tail_refresh_kv_slot_start": int(plan.kv_slot_span.start),
        "kv_tail_refresh_kv_slot_end": int(plan.kv_slot_span.end),
        "kv_tail_refresh_ms": float(refresh_ms),
        # RCM eval consumes these producer-prefixed aliases from the JSONL row.
        "rcm_hyperkv_tail_refresh_enabled": True,
        "rcm_hyperkv_tail_refresh_tokens": completed_tokens,
        "rcm_hyperkv_tail_refresh_requested_tokens": requested_tokens,
        "rcm_hyperkv_tail_refresh_logical_start": int(plan.logical_span.start),
        "rcm_hyperkv_tail_refresh_logical_end": int(plan.logical_span.end),
        "rcm_hyperkv_tail_refresh_ms": float(refresh_ms),
    }
    return values


def _tail_refresh_success_result(
    result: KVMaterializationResult,
    *,
    metadata: dict[str, object],
    refresh_ms: float,
    memory_after: KVRuntimeMemorySnapshot,
    completed_time_s: float,
) -> KVMaterializationResult:
    stats = result.performance_stats or KVMaterializationPerformanceStats()
    total_worker_ms = stats.total_worker_ms
    if total_worker_ms is not None:
        total_worker_ms += refresh_ms
    else:
        total_worker_ms = refresh_ms
    tokens_per_second = stats.tokens_per_second
    if stats.materialize_ms is not None and total_worker_ms > 0:
        source_tokens_per_second = None
        if tokens_per_second is not None and stats.materialize_ms > 0:
            source_tokens = tokens_per_second * (stats.materialize_ms / 1000.0)
            source_tokens_per_second = source_tokens / (total_worker_ms / 1000.0)
        tokens_per_second = source_tokens_per_second
    return replace(
        result,
        producer_metadata=metadata,
        performance_stats=replace(
            stats,
            tail_refresh_ms=refresh_ms,
            total_worker_ms=total_worker_ms,
            tokens_per_second=tokens_per_second,
        ),
        memory_after=memory_after,
        completed_time_s=completed_time_s,
    )


def _tail_refresh_failed_result(
    result: KVMaterializationResult,
    job: KVMaterializationJob,
    metadata: dict[str, object],
    error: str,
    *,
    refresh_ms: float,
    memory_after: KVRuntimeMemorySnapshot,
) -> KVMaterializationResult:
    metadata.update(
        _tail_refresh_metadata(job, refresh_ms=refresh_ms, completed_tokens=0)
    )
    stats = result.performance_stats or KVMaterializationPerformanceStats()
    total_worker_ms = stats.total_worker_ms
    if total_worker_ms is not None:
        total_worker_ms += refresh_ms
    else:
        total_worker_ms = refresh_ms
    return KVMaterializationResult(
        job_id=result.job_id,
        request_id=result.request_id,
        status="failed",
        error=error,
        producer_metadata=metadata,
        performance_stats=replace(
            stats,
            tail_refresh_ms=refresh_ms,
            total_worker_ms=total_worker_ms,
        ),
        memory_before=result.memory_before,
        memory_after=memory_after,
    )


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
