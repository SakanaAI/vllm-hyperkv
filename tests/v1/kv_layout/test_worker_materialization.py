# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Worker materialization executor tests for dynamic KV commands.

Key contracts:
- Source token IDs are sliced from worker request state by logical span.
- Worker materializers receive a constrained context/writer and return typed
  scheduler-ingestible results.
- Missing worker request state fails cleanly before target mutation.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from uuid import uuid4

import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.kv_layout.batch_interfaces import (
    KVMaterializationBatchContext,
    KVMaterializationBatchOutput,
    KVMaterializationBatchPerformanceStats,
    KVMaterializationItemOutput,
)
from vllm.v1.kv_layout.interfaces import (
    KVCacheGeometry,
    KVMaterializationContext,
    KVMaterializationJob,
    KVMaterializationResult,
    KVTailRefreshPlan,
    LogicalTokenSpan,
    PhysicalKVSpan,
)
from vllm.v1.kv_layout.registry import KVLayoutRegistry
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.v1.worker.kv_materialization import KVWorkerMaterializationExecutor
from vllm.v1.worker.kv_tail_refresh import validate_tail_refresh_slot_mapping


class _WritingMaterializer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.contexts: list[KVMaterializationContext] = []
        self.recorded_results: list[KVMaterializationResult] = []
        self.cleaned: list[str] = []

    def supports(self, job: KVMaterializationJob, geometry: KVCacheGeometry) -> bool:
        del job, geometry
        return True

    def materialize(
        self, context: KVMaterializationContext
    ) -> Mapping[str, object] | None:
        self.contexts.append(context)
        assert context.source_token_ids == (30, 31, 32, 33)
        shape = (
            1,
            context.cache_geometry.num_kv_heads,
            context.target_token_count,
            context.cache_geometry.head_size,
        )
        keys = torch.full(shape, 3.0, dtype=torch.float32)
        values = torch.full(shape, 7.0, dtype=torch.float32)
        context.target_writer.write_kv(keys, values)
        return {"source_sum": sum(context.source_token_ids)}

    def cancel(self, job_ids: Collection[str]) -> None:
        del job_ids

    def record_materialization_result(
        self,
        context: KVMaterializationContext,
        result: KVMaterializationResult,
    ) -> None:
        assert context.job_id == result.job_id
        self.recorded_results.append(result)

    def cleanup_request(self, request_id: str) -> None:
        self.cleaned.append(request_id)


class _BatchWritingMaterializer(_WritingMaterializer):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.prepared_batches: list[KVMaterializationBatchContext] = []
        self.batch_contexts: list[KVMaterializationBatchContext] = []
        self.finished_batches: list[str] = []

    def supports_batch(
        self,
        items: Sequence[object],
        geometry: KVCacheGeometry,
    ) -> bool:
        del geometry
        return len(items) >= 2

    def prepare_batch(self, context: KVMaterializationBatchContext) -> None:
        self.prepared_batches.append(context)

    def materialize_batch(
        self, context: KVMaterializationBatchContext
    ) -> KVMaterializationBatchOutput:
        self.batch_contexts.append(context)
        batch_size = len(context.items)
        target_tokens = context.target_writer.target_token_count
        shape = (
            batch_size,
            1,
            context.cache_geometry.num_kv_heads,
            target_tokens,
            context.cache_geometry.head_size,
        )
        keys = torch.empty(shape, dtype=torch.float32)
        values = torch.empty(shape, dtype=torch.float32)
        outputs: list[KVMaterializationItemOutput] = []
        for row, item in enumerate(context.items):
            keys[row].fill_(11.0 + row)
            values[row].fill_(21.0 + row)
            outputs.append(
                KVMaterializationItemOutput(
                    job_id=item.job_id,
                    request_id=item.request_id,
                    request_instance_id=item.request_instance_id,
                    producer_metadata={"batch_row": row},
                )
            )
        sequence_ids = context.target_writer.sequence_ids_tensor
        cache_ids = sequence_ids.unsqueeze(1).expand(-1, target_tokens)
        context.target_writer.write_kv(
            keys,
            values,
            sequence_ids=sequence_ids,
            cache_ids=cache_ids,
            layer_indices=(0,),
        )
        return KVMaterializationBatchOutput(
            batch_id=context.batch_id,
            compatibility_id=context.compatibility_id,
            items=tuple(outputs),
            performance_stats=KVMaterializationBatchPerformanceStats(
                launched_batch_size=batch_size,
                source_token_count=sum(
                    len(item.source_token_ids) for item in context.items
                ),
                target_token_count=batch_size * target_tokens,
            ),
        )

    def finish_batch(self, batch_id: str) -> None:
        self.finished_batches.append(batch_id)


class _TailRefreshRunner:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[KVMaterializationJob, CachedRequestState]] = []

    def refresh_tail_kv(
        self,
        job: KVMaterializationJob,
        request: CachedRequestState,
    ) -> Mapping[str, object] | None:
        self.calls.append((job, request))
        if self.fail:
            raise RuntimeError("tail boom")
        return {"runner_tail_refresh": True}


def _request_state(
    req_id: str = "req",
    *,
    output_token_ids: Sequence[int] | None = None,
    block_ids: tuple[list[int], ...] | None = None,
    num_computed_tokens: int = 6,
) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[10, 11],
        mm_features=[],
        sampling_params=SamplingParams(),
        generator=None,
        block_ids=block_ids or ([0, 1],),
        num_computed_tokens=num_computed_tokens,
        output_token_ids=list(output_token_ids or [30, 31, 32, 33]),
        kv_visible_tokens=num_computed_tokens,
        kv_layout_epoch=0,
    )


def _job(materializer_name: str, request_id: str = "req") -> KVMaterializationJob:
    return KVMaterializationJob(
        job_id=f"{request_id}:job",
        request_id=request_id,
        base_epoch=0,
        source_span=LogicalTokenSpan(2, 6),
        source_spans=(PhysicalKVSpan(0, (0,), token_count=4),),
        target_spans=(PhysicalKVSpan(0, (1,), token_count=2),),
        target_token_count=2,
        producer_name=materializer_name,
        producer_args={},
        commit_mode="barrier",
        trigger_token_index=6,
    )


def _poll_until_results(
    executor: KVWorkerMaterializationExecutor,
    requests: Mapping[str, CachedRequestState],
    *,
    expected_count: int,
) -> tuple[KVMaterializationResult, ...]:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        results = executor.poll(requests)
        if len(results) == expected_count:
            return results
        if results:
            raise AssertionError(
                f"expected {expected_count} KV materialization results, "
                f"got {len(results)}"
            )
        time.sleep(0.01)
    raise AssertionError("timed out waiting for KV materialization result")


def _poll_until_result(
    executor: KVWorkerMaterializationExecutor,
    requests: Mapping[str, CachedRequestState],
) -> KVMaterializationResult:
    return _poll_until_results(executor, requests, expected_count=1)[0]


def test_executor_materializes_with_source_tokens_and_writer() -> None:
    name = f"writer_{uuid4().hex}"
    materializer = _WritingMaterializer(name)
    KVLayoutRegistry.register_worker_materializer(name, lambda: materializer)
    cache = torch.zeros((2, 4, 4, 2, 3), dtype=torch.float32)
    executor = KVWorkerMaterializationExecutor(
        kv_caches=[cache],
        block_size=4,
        device=torch.device("cpu"),
        model_name="unit-test-model",
        target_model=None,
    )

    immediate = executor.submit_commands((_job(name),), {"req": _request_state()})
    assert immediate == ()

    result = _poll_until_result(executor, {"req": _request_state()})

    assert result is not None
    assert result.status == "success"
    assert result.producer_metadata == {"source_sum": 126}
    assert result.performance_stats is not None
    assert result.memory_before is not None
    assert result.memory_after is not None
    assert len(materializer.contexts) == 1
    torch.testing.assert_close(cache[0, 1, :2], torch.full((2, 2, 3), 3.0))
    torch.testing.assert_close(cache[1, 1, :2], torch.full((2, 2, 3), 7.0))
    assert torch.count_nonzero(cache[:, 1, 2:]) == 0


def test_executor_materializes_compatible_jobs_as_one_worker_batch() -> None:
    name = f"batch_writer_{uuid4().hex}"
    materializer = _BatchWritingMaterializer(name)
    KVLayoutRegistry.register_worker_materializer(name, lambda: materializer)
    cache = torch.zeros((2, 6, 4, 2, 3), dtype=torch.float32)
    executor = KVWorkerMaterializationExecutor(
        kv_caches=[cache],
        block_size=4,
        device=torch.device("cpu"),
        model_name="unit-test-model",
        target_model=None,
    )
    job_a = replace(
        _job(name, request_id="req-a"),
        producer_args={"max_batch_size": 4},
        commit_mode="overlap",
        request_instance_id=1,
        target_spans=(PhysicalKVSpan(0, (2,), token_count=2),),
    )
    job_b = replace(
        _job(name, request_id="req-b"),
        producer_args={"max_batch_size": 4},
        commit_mode="overlap",
        request_instance_id=2,
        target_spans=(PhysicalKVSpan(0, (3,), token_count=2),),
    )
    requests = {
        "req-a": _request_state("req-a", output_token_ids=[30, 31, 32, 33]),
        "req-b": _request_state("req-b", output_token_ids=[40, 41, 42, 43]),
    }

    immediate = executor.submit_commands((job_a, job_b), requests)
    results = _poll_until_results(executor, requests, expected_count=2)

    assert immediate == ()
    assert [result.status for result in results] == ["success", "success"]
    assert {result.job_id for result in results} == {job_a.job_id, job_b.job_id}
    assert {
        result.job_id: result.producer_metadata["batch_row"] for result in results
    } == {job_a.job_id: 0, job_b.job_id: 1}
    assert materializer.contexts == []
    assert len(materializer.prepared_batches) == 1
    assert len(materializer.batch_contexts) == 1
    batch_context = materializer.batch_contexts[0]
    assert [item.job_id for item in batch_context.items] == [
        job_a.job_id,
        job_b.job_id,
    ]
    assert [item.source_token_ids for item in batch_context.items] == [
        (30, 31, 32, 33),
        (40, 41, 42, 43),
    ]
    assert materializer.finished_batches == [batch_context.batch_id]
    torch.testing.assert_close(cache[0, 2, :2], torch.full((2, 2, 3), 11.0))
    torch.testing.assert_close(cache[1, 2, :2], torch.full((2, 2, 3), 21.0))
    torch.testing.assert_close(cache[0, 3, :2], torch.full((2, 2, 3), 12.0))
    torch.testing.assert_close(cache[1, 3, :2], torch.full((2, 2, 3), 22.0))
    assert torch.count_nonzero(cache[:, 2:4, 2:]) == 0


def test_executor_source_token_setup_failure_returns_typed_result() -> None:
    name = f"writer_{uuid4().hex}"
    materializer = _WritingMaterializer(name)
    KVLayoutRegistry.register_worker_materializer(name, lambda: materializer)
    cache = torch.zeros((2, 2, 4, 2, 3), dtype=torch.float32)
    executor = KVWorkerMaterializationExecutor(
        kv_caches=[cache],
        block_size=4,
        device=torch.device("cpu"),
        model_name=None,
        target_model=None,
    )
    request = _request_state()
    request.output_token_ids = [-1, 31, 32, 33]

    immediate = executor.submit_commands((_job(name),), {"req": request})
    result = _poll_until_result(executor, {"req": request})

    assert immediate == ()
    assert result.status == "failed"
    assert "source token IDs are unavailable" in (result.error or "")
    assert len(materializer.contexts) == 0
    assert torch.count_nonzero(cache) == 0


def test_executor_writer_setup_failure_returns_typed_result() -> None:
    name = f"writer_{uuid4().hex}"
    materializer = _WritingMaterializer(name)
    KVLayoutRegistry.register_worker_materializer(name, lambda: materializer)
    cache = torch.zeros((2, 2, 4, 2, 3), dtype=torch.float32)
    executor = KVWorkerMaterializationExecutor(
        kv_caches=[cache],
        block_size=4,
        device=torch.device("cpu"),
        model_name=None,
        target_model=None,
    )
    job = replace(
        _job(name),
        target_spans=(
            PhysicalKVSpan(0, (1,), token_count=2),
            PhysicalKVSpan(1, (1,), token_count=2),
        ),
    )

    immediate = executor.submit_commands((job,), {"req": _request_state()})
    result = _poll_until_result(executor, {"req": _request_state()})

    assert immediate == ()
    assert result.status == "failed"
    assert "worker materialization setup failed" in (result.error or "")
    assert "exactly one KV cache group" in (result.error or "")
    assert len(materializer.contexts) == 0
    assert torch.count_nonzero(cache) == 0


def test_executor_missing_request_fails_before_start() -> None:
    name = f"writer_{uuid4().hex}"
    materializer = _WritingMaterializer(name)
    KVLayoutRegistry.register_worker_materializer(name, lambda: materializer)
    cache = torch.zeros((2, 2, 4, 2, 3), dtype=torch.float32)
    executor = KVWorkerMaterializationExecutor(
        kv_caches=[cache],
        block_size=4,
        device=torch.device("cpu"),
        model_name=None,
        target_model=None,
    )

    results = executor.submit_commands((_job(name, request_id="missing"),), {})

    assert len(results) == 1
    assert results[0].status == "failed"
    assert "no cached request state" in (results[0].error or "")
    assert torch.count_nonzero(cache) == 0


def test_executor_runs_tail_refresh_before_success_result() -> None:
    name = f"writer_{uuid4().hex}"
    materializer = _WritingMaterializer(name)
    KVLayoutRegistry.register_worker_materializer(name, lambda: materializer)
    cache = torch.zeros((2, 4, 4, 2, 3), dtype=torch.float32)
    tail_runner = _TailRefreshRunner()
    executor = KVWorkerMaterializationExecutor(
        kv_caches=[cache],
        block_size=4,
        device=torch.device("cpu"),
        model_name="unit-test-model",
        target_model=None,
        tail_refresh_runner=tail_runner,
    )
    job = replace(
        _job(name),
        tail_refresh_plan=KVTailRefreshPlan(
            logical_span=LogicalTokenSpan(6, 8),
            kv_slot_span=LogicalTokenSpan(2, 4),
            block_ids_by_group=((1,),),
        ),
    )
    request = _request_state()
    request.output_token_ids.extend([34, 35])

    immediate = executor.submit_commands((job,), {"req": request})
    result = _poll_until_result(executor, {"req": request})

    assert immediate == ()
    assert result.status == "success"
    assert len(tail_runner.calls) == 1
    assert tail_runner.calls[0][0] == job
    assert result.producer_metadata["source_sum"] == 126
    assert result.producer_metadata["runner_tail_refresh"] is True
    assert result.producer_metadata["rcm_hyperkv_tail_refresh_enabled"] is True
    assert result.producer_metadata["rcm_hyperkv_tail_refresh_tokens"] == 2
    assert result.producer_metadata["rcm_hyperkv_tail_refresh_requested_tokens"] == 2
    assert result.performance_stats is not None
    assert result.performance_stats.tail_refresh_ms is not None
    assert materializer.recorded_results == [result]


def test_executor_turns_tail_refresh_failure_into_failed_result() -> None:
    name = f"writer_{uuid4().hex}"
    materializer = _WritingMaterializer(name)
    KVLayoutRegistry.register_worker_materializer(name, lambda: materializer)
    cache = torch.zeros((2, 4, 4, 2, 3), dtype=torch.float32)
    executor = KVWorkerMaterializationExecutor(
        kv_caches=[cache],
        block_size=4,
        device=torch.device("cpu"),
        model_name="unit-test-model",
        target_model=None,
        tail_refresh_runner=_TailRefreshRunner(fail=True),
    )
    job = replace(
        _job(name),
        tail_refresh_plan=KVTailRefreshPlan(
            logical_span=LogicalTokenSpan(6, 8),
            kv_slot_span=LogicalTokenSpan(2, 4),
            block_ids_by_group=((1,),),
        ),
    )
    request = _request_state()
    request.output_token_ids.extend([34, 35])

    immediate = executor.submit_commands((job,), {"req": request})
    result = _poll_until_result(executor, {"req": request})

    assert immediate == ()
    assert result.status == "failed"
    assert "tail boom" in (result.error or "")
    assert result.producer_metadata["rcm_hyperkv_tail_refresh_tokens"] == 0
    assert result.producer_metadata["rcm_hyperkv_tail_refresh_requested_tokens"] == 2
    assert materializer.recorded_results == [result]


def test_tail_refresh_slot_mapping_authorizes_exact_planned_slots() -> None:
    job = replace(
        _job("slot-test"),
        tail_refresh_plan=KVTailRefreshPlan(
            logical_span=LogicalTokenSpan(8, 12),
            kv_slot_span=LogicalTokenSpan(4, 8),
            block_ids_by_group=((10, 11),),
        ),
    )
    validate_tail_refresh_slot_mapping(
        job,
        {0: torch.tensor([44, 45, 46, 47], dtype=torch.long)},
        block_sizes_by_group=(4,),
    )


def test_tail_refresh_slot_mapping_rejects_out_of_span_slot() -> None:
    job = replace(
        _job("slot-test"),
        tail_refresh_plan=KVTailRefreshPlan(
            logical_span=LogicalTokenSpan(8, 12),
            kv_slot_span=LogicalTokenSpan(4, 8),
            block_ids_by_group=((10, 11),),
        ),
    )

    try:
        validate_tail_refresh_slot_mapping(
            job,
            {0: torch.tensor([44, 45, 46, 99], dtype=torch.long)},
            block_sizes_by_group=(4,),
        )
    except ValueError as exc:
        assert "escaped authorized tail span" in str(exc)
    else:
        raise AssertionError("expected tail refresh slot authorization failure")
