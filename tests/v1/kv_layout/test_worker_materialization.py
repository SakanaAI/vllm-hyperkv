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
from collections.abc import Collection, Mapping
from dataclasses import replace
from uuid import uuid4

import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.kv_layout.interfaces import (
    KVCacheGeometry,
    KVMaterializationContext,
    KVMaterializationJob,
    KVMaterializationResult,
    LogicalTokenSpan,
    PhysicalKVSpan,
)
from vllm.v1.kv_layout.registry import KVLayoutRegistry
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.v1.worker.kv_materialization import KVWorkerMaterializationExecutor


class _WritingMaterializer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.contexts: list[KVMaterializationContext] = []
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

    def cleanup_request(self, request_id: str) -> None:
        self.cleaned.append(request_id)


def _request_state() -> CachedRequestState:
    return CachedRequestState(
        req_id="req",
        prompt_token_ids=[10, 11],
        mm_features=[],
        sampling_params=SamplingParams(),
        generator=None,
        block_ids=([0, 1],),
        num_computed_tokens=6,
        output_token_ids=[30, 31, 32, 33],
        kv_visible_tokens=6,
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


def _poll_until_result(
    executor: KVWorkerMaterializationExecutor,
    requests: Mapping[str, CachedRequestState],
) -> KVMaterializationResult:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        results = executor.poll(requests)
        if results:
            return results[0]
        time.sleep(0.01)
    raise AssertionError("timed out waiting for KV materialization result")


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
