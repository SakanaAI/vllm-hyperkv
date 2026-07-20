# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Lifecycle tests for the core dynamic KV layout manager.

Key contracts:
- Raw-retention commits compact physical rows transactionally.
- Async materialization leases source blocks, keeps targets invisible until
  success, rejects stale results, and records exact overlap lag.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import pytest
import torch

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.kv_layout.config import KVMemoryConfig
from vllm.v1.kv_layout.interfaces import (
    KVCacheGeometry,
    KVMaterializationContext,
    KVMaterializationIntent,
    KVMaterializationJob,
    KVMaterializationPerformanceStats,
    KVMaterializationResult,
    KVRetentionPlan,
    KVVisibleSegment,
    LogicalTokenSpan,
)
from vllm.v1.kv_layout.manager import DynamicKVLayoutManager
from vllm.v1.kv_layout.registry import KVLayoutRegistry


@dataclass(slots=True)
class FakeRequest:
    request_id: str = "req"
    num_prompt_tokens: int = 5
    num_computed_tokens: int = 0
    all_token_ids: Sequence[int] = ()
    dynamic_kv_state: object | None = None
    finished: bool = False

    def is_finished(self) -> bool:
        return self.finished


@dataclass(slots=True)
class FakeKVCacheManager:
    rows: tuple[list[KVCacheBlock], ...]
    next_block_id: int = 100
    replaced_rows: list[tuple[list[KVCacheBlock], ...]] = field(default_factory=list)
    reserved_history: list[tuple[tuple[KVCacheBlock, ...], ...]] = field(
        default_factory=list
    )

    def replace_dynamic_blocks(
        self, request_id: str, retained_blocks: tuple[Sequence[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        new_rows = tuple(list(group) for group in retained_blocks)
        retained_ids = {id(block) for group in new_rows for block in group}
        for block in [block for group in self.rows for block in group]:
            if id(block) not in retained_ids:
                block.ref_cnt -= 1
        self.rows = new_rows
        self.replaced_rows.append(new_rows)
        return KVCacheBlocks(self.rows)

    def reserve_dynamic_blocks(
        self, num_blocks_per_group: int
    ) -> tuple[tuple[KVCacheBlock, ...], ...]:
        rows: list[tuple[KVCacheBlock, ...]] = []
        for _ in self.rows:
            blocks = []
            for _ in range(num_blocks_per_group):
                block = KVCacheBlock(block_id=self.next_block_id, ref_cnt=1)
                self.next_block_id += 1
                blocks.append(block)
            rows.append(tuple(blocks))
        reserved = tuple(rows)
        self.reserved_history.append(reserved)
        return reserved

    def lease_dynamic_blocks(self, blocks: tuple[Sequence[KVCacheBlock], ...]) -> None:
        for block in [block for group in blocks for block in group]:
            block.ref_cnt += 1

    def release_dynamic_blocks(
        self, blocks: tuple[Sequence[KVCacheBlock], ...]
    ) -> None:
        for block in [block for group in blocks for block in group]:
            block.ref_cnt -= 1

    def free_dynamic_reserved_blocks(
        self, blocks: tuple[Sequence[KVCacheBlock], ...]
    ) -> None:
        self.release_dynamic_blocks(blocks)


class DummyProducer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.submitted: list[KVMaterializationJob] = []
        self.results: list[KVMaterializationResult] = []
        self.cancelled: list[str] = []

    def supports(self, job: KVMaterializationJob) -> bool:
        return True

    def submit(self, jobs: Sequence[KVMaterializationJob]) -> Sequence[str]:
        self.submitted.extend(jobs)
        return [job.job_id for job in jobs]

    def poll(self) -> Sequence[KVMaterializationResult]:
        results = tuple(self.results)
        self.results.clear()
        return results

    def cancel(self, job_ids: Collection[str]) -> None:
        self.cancelled.extend(job_ids)


class DummyWorkerMaterializer:
    def __init__(self, name: str) -> None:
        self.name = name

    def supports(self, job: KVMaterializationJob, geometry: KVCacheGeometry) -> bool:
        del job, geometry
        return True

    def materialize(self, context: KVMaterializationContext) -> dict[str, object]:
        del context
        return {}

    def cancel(self, job_ids: Collection[str]) -> None:
        del job_ids

    def cleanup_request(self, request_id: str) -> None:
        del request_id


def _blocks(count: int, start_id: int = 0) -> list[KVCacheBlock]:
    return [KVCacheBlock(block_id=start_id + i, ref_cnt=1) for i in range(count)]


class NoSliceTokenSequence(Sequence[int]):
    def __init__(self, length: int) -> None:
        self.length = length
        self.slice_count = 0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int | slice) -> int:
        if isinstance(index, slice):
            self.slice_count += 1
            raise AssertionError("dynamic policy context must not slice token ids")
        if index < 0 or index >= self.length:
            raise IndexError(index)
        return index


class RecordingPolicy:
    name = "recording"

    def __init__(self, expected_token_ids: Sequence[int]) -> None:
        self.expected_token_ids = expected_token_ids
        self.called = False
        self.computed_token_count = 0

    def add_tokens_prefill(self, context):
        del context
        return None

    def add_tokens_decode(self, context):
        assert context.token_ids is self.expected_token_ids
        self.called = True
        self.computed_token_count = context.computed_token_count
        return None


@dataclass(frozen=True, slots=True)
class FakeSchedulerCacheConfig:
    enable_prefix_caching: bool = False


@dataclass(frozen=True, slots=True)
class FakeKVCacheGroup:
    kv_cache_spec: FullAttentionSpec


@dataclass(frozen=True, slots=True)
class FakeKVCacheConfig:
    kv_cache_groups: tuple[FakeKVCacheGroup, ...]


class FakeSamplingParams:
    prompt_logprobs = None


@dataclass(slots=True)
class FakeSchedulerRequest:
    kv_memory_config: KVMemoryConfig
    resumable: bool = True
    sampling_params: FakeSamplingParams = field(default_factory=FakeSamplingParams)
    prompt_embeds: object | None = None
    mm_features: tuple[object, ...] = ()


def _init_manager(
    request: FakeRequest, config: KVMemoryConfig, block_count: int = 4
) -> tuple[DynamicKVLayoutManager, FakeKVCacheManager]:
    manager = DynamicKVLayoutManager(block_size=4)
    manager.init_request(request, config)  # type: ignore[arg-type]
    kv_manager = FakeKVCacheManager(rows=(_blocks(block_count),))
    manager.on_tokens_scheduled(
        request,  # type: ignore[arg-type]
        old_computed_token_count=0,
        new_computed_token_count=block_count * 4,
        current_blocks=KVCacheBlocks(kv_manager.rows),
    )
    request.num_computed_tokens = block_count * 4
    return manager, kv_manager


def test_dynamic_kv_rejects_resumable_sessions() -> None:
    scheduler = object.__new__(Scheduler)
    scheduler.cache_config = FakeSchedulerCacheConfig()
    scheduler.speculative_config = None
    scheduler.use_pp = False
    scheduler.is_encoder_decoder = False
    scheduler.use_v2_model_runner = False
    scheduler.dcp_world_size = 1
    scheduler.pcp_world_size = 1
    scheduler.kv_cache_config = FakeKVCacheConfig(
        kv_cache_groups=(
            FakeKVCacheGroup(
                kv_cache_spec=FullAttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                )
            ),
        )
    )
    request = FakeSchedulerRequest(
        kv_memory_config=KVMemoryConfig.from_object({"policy": "dynamic_noop"})
    )

    with pytest.raises(ValueError, match="resumable sessions"):
        scheduler._validate_dynamic_kv_request(request)  # type: ignore[arg-type]


def test_decode_policy_context_borrows_token_ids_without_prefix_slice() -> None:
    token_ids = NoSliceTokenSequence(length=32)
    request = FakeRequest(
        num_prompt_tokens=4,
        num_computed_tokens=16,
        all_token_ids=token_ids,
    )
    config = KVMemoryConfig.from_object({"policy": "dynamic_noop"})
    manager = DynamicKVLayoutManager(block_size=4)
    manager.init_request(request, config)  # type: ignore[arg-type]
    policy = RecordingPolicy(expected_token_ids=token_ids)
    request.dynamic_kv_state.policy = policy

    decision = manager.maybe_decide_after_decode(request)  # type: ignore[arg-type]

    assert decision is None
    assert token_ids.slice_count == 0
    assert policy.called
    assert policy.computed_token_count == 16


def test_raw_retention_commit_compacts_visible_rows() -> None:
    request = FakeRequest()
    config = KVMemoryConfig.from_object(
        {"policy": "prompt_sliding_tail", "policy_args": {"tail_tokens": 4}}
    )
    manager, kv_manager = _init_manager(request, config)

    plan = manager.maybe_decide_after_decode(request)  # type: ignore[arg-type]
    assert plan is not None
    assert not isinstance(plan, KVMaterializationIntent)
    retained = request.dynamic_kv_state.retained_blocks_by_group(
        plan.retained_logical_blocks
    )
    kv_manager.replace_dynamic_blocks(request.request_id, retained)
    manager.commit_retention_plan(request, plan)  # type: ignore[arg-type]

    state = request.dynamic_kv_state
    assert state.layout_epoch == 1
    assert state.visible_token_count == 12
    assert state.retained_logical_blocks == (0, 1, 3)
    assert [block.block_id for block in kv_manager.rows[0]] == [0, 1, 3]
    assert state.pending_worker_update
    assert state.stats.evicted_tokens == 4


def test_retention_plan_validation_runs_before_physical_row_replace() -> None:
    request = FakeRequest()
    config = KVMemoryConfig.from_object(
        {"policy": "prompt_sliding_tail", "policy_args": {"tail_tokens": 4}}
    )
    manager, kv_manager = _init_manager(request, config)
    bad_plan = KVRetentionPlan(
        request_id=request.request_id,
        base_epoch=0,
        retained_logical_blocks=(0,),
        visible_segments=(
            KVVisibleSegment(
                kind="raw",
                logical_span=LogicalTokenSpan(0, 4),
                physical_token_count=4,
            ),
        ),
        visible_token_count=8,
        evicted_token_count=4,
        reason="bad-custom-policy",
    )

    with pytest.raises(ValueError, match="visible_token_count"):
        manager.validate_retention_plan(request, bad_plan)  # type: ignore[arg-type]

    state = request.dynamic_kv_state
    assert state.layout_epoch == 0
    assert state.visible_token_count == 16
    assert [block.block_id for block in kv_manager.rows[0]] == [0, 1, 2, 3]


def test_materialization_rejects_uncommitted_source_token_budget() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "overlap",
            "max_uncommitted_source_tokens_per_request": 3,
        }
    )
    manager, kv_manager = _init_manager(request, config)
    intent = KVMaterializationIntent(
        request_id=request.request_id,
        base_epoch=0,
        source_span=LogicalTokenSpan(4, 8),
        target_token_count=4,
        producer_name="not-needed",
        commit_mode="overlap",
        reason="unit-test",
    )

    with pytest.raises(ValueError, match="max_uncommitted_source_tokens"):
        manager.start_materialization(
            request,
            intent,
            kv_manager,  # type: ignore[arg-type]
        )

    assert kv_manager.reserved_history == []
    assert request.dynamic_kv_state.active_job_ids == set()


def test_overlap_materialization_commits_target_after_success() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "overlap",
            "max_compression_lag_tokens": 8,
        }
    )
    manager, kv_manager = _init_manager(request, config)
    producer_name = f"dummy_{uuid4().hex}"
    producer = DummyProducer(producer_name)
    KVLayoutRegistry.register_producer(producer_name, lambda: producer)

    intent = KVMaterializationIntent(
        request_id=request.request_id,
        base_epoch=0,
        source_span=LogicalTokenSpan(4, 8),
        target_token_count=4,
        producer_name=producer_name,
        commit_mode="overlap",
        reason="unit-test",
    )
    job = manager.start_materialization(
        request,
        intent,
        kv_manager,  # type: ignore[arg-type]
    )

    source_block = kv_manager.rows[0][1]
    target_block_id = producer.submitted[0].target_spans[0].block_ids[0]
    assert job.job_id == producer.submitted[0].job_id
    assert source_block.ref_cnt == 2
    assert [block.block_id for block in kv_manager.rows[0]] == [0, 1, 2, 3]
    assert target_block_id not in [block.block_id for block in kv_manager.rows[0]]

    request.num_computed_tokens = 20
    producer.results.append(
        KVMaterializationResult(
            job_id=job.job_id,
            request_id=request.request_id,
            status="success",
        )
    )
    failed = manager.poll_materialization_results(
        {request.request_id: request},
        kv_manager,  # type: ignore[arg-type]
    )

    state = request.dynamic_kv_state
    assert failed == ()
    assert state.layout_epoch == 1
    assert [block.block_id for block in kv_manager.rows[0]] == [0, 100, 2, 3]
    assert source_block.ref_cnt == 0
    assert kv_manager.rows[0][1].ref_cnt == 1
    assert state.stats.max_compression_lag_tokens == 4
    assert state.events[-1].commit_token_index == 20
    assert state.events[-1].status == "success"
    assert state.pending_worker_update


def test_overlap_materialization_records_compression_vs_tail_telemetry(
    tmp_path: Path,
) -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "overlap",
            "max_compression_lag_tokens": 8,
        }
    )
    manager, kv_manager = _init_manager(request, config)
    producer_name = f"dummy_{uuid4().hex}"
    producer = DummyProducer(producer_name)
    KVLayoutRegistry.register_producer(producer_name, lambda: producer)
    metrics_path = tmp_path / "dynamic_kv_metrics.jsonl"

    job = manager.start_materialization(
        request,  # type: ignore[arg-type]
        KVMaterializationIntent(
            request_id=request.request_id,
            base_epoch=0,
            source_span=LogicalTokenSpan(4, 8),
            target_token_count=4,
            producer_name=producer_name,
            producer_args={"metrics_jsonl_path": str(metrics_path)},
            commit_mode="overlap",
            reason="unit-test",
        ),
        kv_manager,
    )

    appended_block = KVCacheBlock(block_id=200, ref_cnt=1)
    kv_manager.rows = (kv_manager.rows[0] + [appended_block],)
    manager.on_tokens_scheduled(
        request,  # type: ignore[arg-type]
        old_computed_token_count=16,
        new_computed_token_count=20,
        current_blocks=KVCacheBlocks(kv_manager.rows),
    )
    request.num_computed_tokens = 20
    producer.results.append(
        KVMaterializationResult(
            job_id=job.job_id,
            request_id=request.request_id,
            status="success",
            producer_metadata={"worker": True},
            performance_stats=KVMaterializationPerformanceStats(
                queue_wait_ms=1.25,
                materialize_ms=2.5,
                write_ms=0.25,
                total_worker_ms=3.0,
                tokens_per_second=1600.0,
            ),
        )
    )

    failed = manager.poll_materialization_results(
        {request.request_id: request},
        kv_manager,  # type: ignore[arg-type]
    )

    assert failed == ()
    state = request.dynamic_kv_state
    metadata = state.materialized_segments[-1].producer_metadata
    assert metadata["worker"] is True
    assert metadata["vllm_dynamic_kv_tail_generation_token_count"] == 4
    assert metadata["vllm_dynamic_kv_commit_lag_tokens"] == 4
    assert metadata["vllm_dynamic_kv_worker_materialize_ms"] == 2.5
    assert metadata["vllm_dynamic_kv_queue_wait_ms"] == 1.25
    assert metadata["vllm_dynamic_kv_tail_schedule_ms"] is not None
    event = state.events[-1]
    assert event.tail_generation_token_count == 4
    assert event.commit_lag_tokens == 4
    assert event.materialize_ms == 2.5
    assert event.queue_wait_ms == 1.25
    assert event.tail_overlap_window_ms is not None

    rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["event"] == "vllm_dynamic_kv_materialization_result"
    assert rows[0]["job_id"] == job.job_id
    assert rows[0]["status"] == "success"
    assert rows[0]["vllm_dynamic_kv_tail_generation_token_count"] == 4
    assert rows[0]["vllm_dynamic_kv_worker_materialize_ms"] == 2.5


def test_worker_materialization_command_commits_after_worker_result() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "barrier",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    materializer_name = f"worker_{uuid4().hex}"
    materializer = DummyWorkerMaterializer(materializer_name)
    KVLayoutRegistry.register_worker_materializer(
        materializer_name, lambda: materializer
    )

    intent = KVMaterializationIntent(
        request_id=request.request_id,
        base_epoch=0,
        source_span=LogicalTokenSpan(4, 8),
        target_token_count=4,
        producer_name=materializer_name,
        commit_mode="barrier",
        reason="unit-test",
    )
    job = manager.start_materialization(
        request,
        intent,
        kv_manager,  # type: ignore[arg-type]
    )

    commands = manager.take_pending_worker_commands()
    assert commands == (job,)
    assert manager.take_pending_worker_commands() == ()
    assert request.dynamic_kv_state.active_job_ids == {job.job_id}
    assert manager.has_worker_materialization_jobs()
    assert manager.has_blocking_worker_materialization_jobs()

    failed = manager.handle_materialization_results(
        (
            KVMaterializationResult(
                job_id=job.job_id,
                request_id=request.request_id,
                status="success",
                producer_metadata={"worker": True},
            ),
        ),
        {request.request_id: request},
        kv_manager,  # type: ignore[arg-type]
    )

    assert failed == ()
    assert [block.block_id for block in kv_manager.rows[0]] == [0, 100, 2, 3]
    assert request.dynamic_kv_state.layout_epoch == 1
    metadata = request.dynamic_kv_state.materialized_segments[-1].producer_metadata
    assert metadata["worker"] is True
    assert "vllm_dynamic_kv_scheduler_latency_ms" in metadata


def test_overlap_worker_materialization_does_not_globally_block_before_lag_cap() -> (
    None
):
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "overlap",
            "max_compression_lag_tokens": 4,
        }
    )
    manager, kv_manager = _init_manager(request, config)
    materializer_name = f"worker_{uuid4().hex}"
    materializer = DummyWorkerMaterializer(materializer_name)
    KVLayoutRegistry.register_worker_materializer(
        materializer_name, lambda: materializer
    )

    job = manager.start_materialization(
        request,  # type: ignore[arg-type]
        KVMaterializationIntent(
            request_id=request.request_id,
            base_epoch=0,
            source_span=LogicalTokenSpan(4, 8),
            target_token_count=4,
            producer_name=materializer_name,
            commit_mode="overlap",
            reason="unit-test",
        ),
        kv_manager,
    )

    assert manager.has_worker_materialization_jobs()
    assert not manager.has_blocking_worker_materialization_jobs()
    request.num_computed_tokens = job.trigger_token_index + 3
    early_decision = manager.backpressure_decision(request)  # type: ignore[arg-type]
    assert not early_decision.should_block
    request.num_computed_tokens = job.trigger_token_index + 4
    decision = manager.backpressure_decision(request)  # type: ignore[arg-type]
    assert decision.should_block
    assert decision.active_job_id == job.job_id


def test_required_tail_refresh_plan_covers_downstream_raw_tokens() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "barrier",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    materializer_name = f"worker_{uuid4().hex}"
    materializer = DummyWorkerMaterializer(materializer_name)
    KVLayoutRegistry.register_worker_materializer(
        materializer_name, lambda: materializer
    )

    job = manager.start_materialization(
        request,  # type: ignore[arg-type]
        KVMaterializationIntent(
            request_id=request.request_id,
            base_epoch=0,
            source_span=LogicalTokenSpan(4, 8),
            target_token_count=4,
            producer_name=materializer_name,
            commit_mode="barrier",
            reason="unit-test",
            tail_refresh_mode="required",
        ),
        kv_manager,
    )

    assert job.tail_refresh_plan is not None
    assert job.tail_refresh_plan.logical_span == LogicalTokenSpan(8, 16)
    assert job.tail_refresh_plan.kv_slot_span == LogicalTokenSpan(8, 16)
    assert job.tail_refresh_plan.block_ids_by_group == ((0, 100, 2, 3),)


def test_required_tail_refresh_rejects_non_block_aligned_target_with_tail() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "barrier",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    materializer_name = f"worker_{uuid4().hex}"
    materializer = DummyWorkerMaterializer(materializer_name)
    KVLayoutRegistry.register_worker_materializer(
        materializer_name, lambda: materializer
    )

    with pytest.raises(ValueError, match="block-aligned target_token_count"):
        manager.start_materialization(
            request,  # type: ignore[arg-type]
            KVMaterializationIntent(
                request_id=request.request_id,
                base_epoch=0,
                source_span=LogicalTokenSpan(4, 8),
                target_token_count=2,
                producer_name=materializer_name,
                commit_mode="barrier",
                reason="unit-test",
                tail_refresh_mode="required",
            ),
            kv_manager,
        )

    assert request.dynamic_kv_state.active_job_ids == set()


def test_non_block_aligned_materialized_tail_does_not_register_raw_source() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "barrier",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    materializer_name = f"worker_{uuid4().hex}"
    materializer = DummyWorkerMaterializer(materializer_name)
    KVLayoutRegistry.register_worker_materializer(
        materializer_name, lambda: materializer
    )
    job = manager.start_materialization(
        request,  # type: ignore[arg-type]
        KVMaterializationIntent(
            request_id=request.request_id,
            base_epoch=0,
            source_span=LogicalTokenSpan(12, 16),
            target_token_count=1,
            producer_name=materializer_name,
            commit_mode="barrier",
            reason="unit-test",
        ),
        kv_manager,
    )
    manager.handle_materialization_results(
        (
            KVMaterializationResult(
                job_id=job.job_id,
                request_id=request.request_id,
                status="success",
            ),
        ),
        {request.request_id: request},
        kv_manager,  # type: ignore[arg-type]
    )
    state = request.dynamic_kv_state
    assert state.visible_token_count == 13
    assert [block.block_id for block in kv_manager.rows[0]] == [0, 1, 2, 100]

    appended_block = KVCacheBlock(block_id=200, ref_cnt=1)
    kv_manager.rows = (kv_manager.rows[0] + [appended_block],)
    manager.on_tokens_scheduled(
        request,  # type: ignore[arg-type]
        old_computed_token_count=16,
        new_computed_token_count=20,
        current_blocks=KVCacheBlocks(kv_manager.rows),
    )

    assert state.visible_token_count == 17
    assert 4 not in state.logical_block_to_blocks
    assert 4 in state.retained_logical_blocks
    assert 4 not in state.make_context(20).retained_logical_blocks
    assert [block.block_id for block in state.visible_blocks_by_group[0]] == [
        0,
        1,
        2,
        100,
        200,
    ]

    manager.on_tokens_scheduled(
        request,  # type: ignore[arg-type]
        old_computed_token_count=20,
        new_computed_token_count=21,
        current_blocks=KVCacheBlocks(kv_manager.rows),
    )

    assert state.visible_token_count == 18
    assert 4 in state.retained_logical_blocks
    assert 5 in state.retained_logical_blocks
    assert 4 not in state.make_context(21).retained_logical_blocks
    assert 5 not in state.make_context(21).retained_logical_blocks
    assert state.layout.visible_token_count == 18


def test_barrier_materialization_blocks_only_the_active_request() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "barrier",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    producer_name = f"dummy_{uuid4().hex}"
    producer = DummyProducer(producer_name)
    KVLayoutRegistry.register_producer(producer_name, lambda: producer)

    intent = KVMaterializationIntent(
        request_id=request.request_id,
        base_epoch=0,
        source_span=LogicalTokenSpan(4, 8),
        target_token_count=4,
        producer_name=producer_name,
        commit_mode="barrier",
        reason="unit-test",
    )
    manager.start_materialization(request, intent, kv_manager)  # type: ignore[arg-type]

    decision = manager.backpressure_decision(request)  # type: ignore[arg-type]

    assert decision.should_block
    assert not decision.should_fail
    assert decision.reason == "barrier materialization pending"


def test_backpressure_uses_worst_active_materialization_job() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "overlap",
            "max_inflight_jobs_per_request": 2,
            "max_compression_lag_tokens": 8,
            "backpressure_action": "fail",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    producer_name = f"dummy_{uuid4().hex}"
    producer = DummyProducer(producer_name)
    KVLayoutRegistry.register_producer(producer_name, lambda: producer)

    first_job = manager.start_materialization(
        request,  # type: ignore[arg-type]
        KVMaterializationIntent(
            request_id=request.request_id,
            base_epoch=0,
            source_span=LogicalTokenSpan(4, 8),
            target_token_count=4,
            producer_name=producer_name,
            commit_mode="overlap",
            reason="unit-test",
        ),
        kv_manager,
    )
    request.num_computed_tokens = 20
    manager.start_materialization(
        request,  # type: ignore[arg-type]
        KVMaterializationIntent(
            request_id=request.request_id,
            base_epoch=0,
            source_span=LogicalTokenSpan(8, 12),
            target_token_count=4,
            producer_name=producer_name,
            commit_mode="overlap",
            reason="unit-test",
        ),
        kv_manager,
    )
    request.num_computed_tokens = 25

    decision = manager.backpressure_decision(request)  # type: ignore[arg-type]

    assert decision.should_fail
    assert not decision.should_block
    assert decision.active_job_id == first_job.job_id
    assert decision.compression_lag_tokens == 9
    assert request.dynamic_kv_state.stats.current_compression_lag_tokens == 9


def test_overlap_backpressure_blocks_at_exact_lag_cap() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "overlap",
            "max_compression_lag_tokens": 2,
            "backpressure_action": "stall",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    producer_name = f"dummy_{uuid4().hex}"
    producer = DummyProducer(producer_name)
    KVLayoutRegistry.register_producer(producer_name, lambda: producer)

    job = manager.start_materialization(
        request,  # type: ignore[arg-type]
        KVMaterializationIntent(
            request_id=request.request_id,
            base_epoch=0,
            source_span=LogicalTokenSpan(4, 8),
            target_token_count=4,
            producer_name=producer_name,
            commit_mode="overlap",
            reason="unit-test",
        ),
        kv_manager,
    )
    request.num_computed_tokens = job.trigger_token_index + 1
    early_decision = manager.backpressure_decision(request)  # type: ignore[arg-type]
    assert not early_decision.should_block

    request.num_computed_tokens = job.trigger_token_index + 2
    decision = manager.backpressure_decision(request)  # type: ignore[arg-type]

    assert decision.should_block
    assert not decision.should_fail
    assert decision.active_job_id == job.job_id
    assert decision.reason == "max_compression_lag_tokens reached"
    assert decision.compression_lag_tokens == 2


def test_materialization_job_carries_overlap_provenance() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "policy_variant": "overlap_no_refresh",
            "commit_mode": "overlap",
            "pending_output_mode": "continue_until_commit",
            "max_compression_lag_tokens": 4,
            "preemption_mode": "fail",
            "preemption_error_code": "hyperkv_overlap_preempted",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    producer_name = f"dummy_{uuid4().hex}"
    producer = DummyProducer(producer_name)
    KVLayoutRegistry.register_producer(producer_name, lambda: producer)

    job = manager.start_materialization(
        request,  # type: ignore[arg-type]
        KVMaterializationIntent(
            request_id=request.request_id,
            base_epoch=0,
            source_span=LogicalTokenSpan(4, 8),
            target_token_count=4,
            producer_name=producer_name,
            commit_mode="overlap",
            reason="unit-test",
        ),
        kv_manager,
    )

    assert job.policy_variant == "overlap_no_refresh"
    assert job.pending_output_mode == "continue_until_commit"
    assert job.max_compression_lag_tokens == 4
    assert job.preemption_mode == "fail"
    assert job.preemption_error_code == "hyperkv_overlap_preempted"
    assert job.retained_tail_span == LogicalTokenSpan(8, 16)


def test_stale_materialization_result_releases_reserved_blocks() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "overlap",
        }
    )
    manager, kv_manager = _init_manager(request, config)
    producer_name = f"dummy_{uuid4().hex}"
    producer = DummyProducer(producer_name)
    KVLayoutRegistry.register_producer(producer_name, lambda: producer)

    intent = KVMaterializationIntent(
        request_id=request.request_id,
        base_epoch=0,
        source_span=LogicalTokenSpan(4, 8),
        target_token_count=4,
        producer_name=producer_name,
        commit_mode="overlap",
        reason="unit-test",
    )
    job = manager.start_materialization(
        request,
        intent,
        kv_manager,  # type: ignore[arg-type]
    )
    source_block = kv_manager.rows[0][1]
    target_block = kv_manager.reserved_history[-1][0][0]
    request.dynamic_kv_state.layout_epoch = 1
    producer.results.append(
        KVMaterializationResult(
            job_id=job.job_id,
            request_id=request.request_id,
            status="success",
        )
    )

    failed = manager.poll_materialization_results(
        {request.request_id: request},
        kv_manager,  # type: ignore[arg-type]
    )

    assert failed == ()
    assert [block.block_id for block in kv_manager.rows[0]] == [0, 1, 2, 3]
    assert source_block.ref_cnt == 1
    assert target_block.ref_cnt == 0
    assert request.dynamic_kv_state.events[-1].error == "stale materialization result"


def test_failed_materialization_result_requests_failure_and_keeps_raw() -> None:
    request = FakeRequest(num_prompt_tokens=0)
    config = KVMemoryConfig.from_object(
        {
            "policy": "prompt_sliding_tail",
            "policy_args": {"tail_tokens": 16},
            "commit_mode": "overlap",
            "fail_on_materialization_error": True,
        }
    )
    manager, kv_manager = _init_manager(request, config)
    producer_name = f"dummy_{uuid4().hex}"
    producer = DummyProducer(producer_name)
    KVLayoutRegistry.register_producer(producer_name, lambda: producer)

    intent = KVMaterializationIntent(
        request_id=request.request_id,
        base_epoch=0,
        source_span=LogicalTokenSpan(4, 8),
        target_token_count=4,
        producer_name=producer_name,
        commit_mode="overlap",
        reason="unit-test",
    )
    job = manager.start_materialization(
        request,
        intent,
        kv_manager,  # type: ignore[arg-type]
    )
    producer.results.append(
        KVMaterializationResult(
            job_id=job.job_id,
            request_id=request.request_id,
            status="failed",
            error="boom",
        )
    )

    failed = manager.poll_materialization_results(
        {request.request_id: request},
        kv_manager,  # type: ignore[arg-type]
    )

    assert failed == (request.request_id,)
    assert [block.block_id for block in kv_manager.rows[0]] == [0, 1, 2, 3]
    assert request.dynamic_kv_state.stats.failed_materialization_jobs == 1
    assert request.dynamic_kv_state.events[-1].error == "boom"
