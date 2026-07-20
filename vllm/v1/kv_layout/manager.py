# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core dynamic KV layout state manager.

Logical positions stay append-only; workers receive committed row replacements.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_layout.block_utils import (
    _copy_visible_blocks,
    _logical_blocks_for_block_span,
    _logical_blocks_for_range,
    _physical_spans,
    _raw_visible_token_count,
    _replace_visible_block_rows,
    _replace_visible_block_rows_with_start,
    _segments_from_state,
)
from vllm.v1.kv_layout.config import KVMemoryConfig
from vllm.v1.kv_layout.interfaces import (
    KVBackpressureDecision,
    KVJobLifecycleState,
    KVLayoutStats,
    KVMaterializationEvent,
    KVMaterializationIntent,
    KVMaterializationJob,
    KVMaterializationResult,
    KVPolicyDecision,
    KVRetentionPlan,
    KVSegmentProducer,
    KVTailRefreshPlan,
    KVVisibleSegment,
    LogicalTokenSpan,
)
from vllm.v1.kv_layout.layout import VirtualBlockTable
from vllm.v1.kv_layout.registry import KVLayoutRegistry
from vllm.v1.kv_layout.state import DynamicKVRequestState, KVMaterializationJobState

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request


logger = init_logger(__name__)


class DynamicKVLayoutManager:
    def __init__(self, block_size: int) -> None:
        self.block_size = block_size
        self._next_job_index = 0
        self._jobs: dict[str, KVMaterializationJobState] = {}
        self._request_to_jobs: dict[str, set[str]] = defaultdict(set)
        self._producer_to_jobs: dict[str, set[str]] = defaultdict(set)
        self._producers: dict[str, KVSegmentProducer] = {}
        self._reserved_target_blocks = 0

    def init_request(self, request: Request, config: KVMemoryConfig) -> None:
        policy = KVLayoutRegistry.get_policy(config.policy, config.policy_args)
        stats = KVLayoutStats(policy_name=config.policy)
        request.dynamic_kv_state = DynamicKVRequestState(
            request_id=request.request_id,
            config=config,
            policy=policy,
            prompt_token_count=request.num_prompt_tokens,
            block_size=self.block_size,
            layout=VirtualBlockTable.empty(request.request_id),
            stats=stats,
        )

    def reset_request_after_preemption(self, request: Request) -> None:
        state = request.dynamic_kv_state
        if state is None:
            return
        state.layout = VirtualBlockTable.empty(request.request_id)
        state.layout_epoch = 0
        state.visible_token_count = 0
        state.retained_logical_blocks = ()
        state.logical_block_to_blocks.clear()
        state.visible_blocks_by_group = ()
        state.materialized_segments = ()
        state.active_job_ids.clear()
        state.pending_worker_update = False
        if state.stats is not None:
            state.stats.layout_epoch = 0
            state.stats.retained_raw_tokens = 0
            state.stats.evicted_tokens = 0
            state.stats.source_block_count = 0
            state.stats.target_block_count = 0
            state.stats.current_compression_lag_tokens = 0

    def clear_request(self, request: Request) -> None:
        request.dynamic_kv_state = None

    def cancel_request(
        self, request: Request, kv_cache_manager: KVCacheManager
    ) -> None:
        state = request.dynamic_kv_state
        if state is None:
            return
        job_ids = tuple(state.active_job_ids)
        jobs_by_producer: dict[str, list[str]] = defaultdict(list)
        for job_id in job_ids:
            job_state = self._jobs.get(job_id)
            if job_state is not None and not job_state.use_worker_materializer:
                jobs_by_producer[job_state.job.producer_name].append(job_id)
        for producer_name, producer_job_ids in jobs_by_producer.items():
            producer = self._producers.get(producer_name)
            if producer is None:
                continue
            with suppress(Exception):
                producer.cancel(producer_job_ids)
        for job_id in job_ids:
            job_state = self._jobs.get(job_id)
            if job_state is None:
                continue
            self._record_materialization_event(
                request,
                job_state,
                status="cancelled",
                lifecycle_state="raw_retired",
                commit_token_index=None,
                completed_time_s=time.monotonic(),
                error="request cancelled",
            )
            self._cleanup_job_state(
                job_state,
                kv_cache_manager,
                release_source_lease=True,
                release_target_blocks=True,
            )
            state.active_job_ids.discard(job_id)

    def on_tokens_scheduled(
        self,
        request: Request,
        old_computed_token_count: int,
        new_computed_token_count: int,
        current_blocks: KVCacheBlocks,
    ) -> None:
        state = request.dynamic_kv_state
        if state is None or not state.enabled:
            return
        if new_computed_token_count < old_computed_token_count:
            raise ValueError("dynamic KV computed-token count cannot move backward")

        self._record_tail_generation_schedule(
            state=state,
            old_computed_token_count=old_computed_token_count,
            new_computed_token_count=new_computed_token_count,
        )

        old_visible_token_count = state.visible_token_count
        self._register_new_logical_blocks(
            state=state,
            old_computed_token_count=old_computed_token_count,
            new_computed_token_count=new_computed_token_count,
            current_blocks=current_blocks,
        )
        state.visible_token_count += new_computed_token_count - old_computed_token_count
        state.visible_blocks_by_group = _copy_visible_blocks(
            current_blocks.blocks, state.visible_token_count, state.block_size
        )
        # Keep layout-visible raw blocks even when they are not source-leaseable.
        # A non-block-aligned materialized segment can put new raw tokens behind
        # a physical row that also contains materialized tokens; those logical
        # blocks intentionally stay out of logical_block_to_blocks, but dropping
        # them here would make the virtual layout's physical-token sum drift from
        # visible_token_count on the next append.
        for logical_block in _logical_blocks_for_range(
            old_computed_token_count,
            new_computed_token_count,
            state.block_size,
        ):
            if logical_block not in state.retained_logical_blocks:
                state.retained_logical_blocks += (logical_block,)
        state.retained_logical_blocks = tuple(
            sorted(set(state.retained_logical_blocks))
        )
        state.layout = self._make_layout(
            state=state,
            computed_token_count=new_computed_token_count,
        )
        if state.stats is not None:
            state.stats.retained_raw_tokens = _raw_visible_token_count(
                state.retained_logical_blocks,
                new_computed_token_count,
                state.block_size,
            )
            state.stats.source_block_count = len(state.retained_logical_blocks)
        if (
            old_visible_token_count
            and state.visible_token_count < old_visible_token_count
        ):
            raise ValueError("dynamic KV visible-token count cannot shrink on append")

    def maybe_decide_after_decode(self, request: Request) -> KVPolicyDecision | None:
        state = request.dynamic_kv_state
        if state is None or not state.enabled:
            return None
        if state.active_job_ids:
            return None
        if request.num_computed_tokens <= request.num_prompt_tokens:
            return None
        # ``KVPolicyContext.token_ids`` is a borrowed read-only sequence for
        # the current decision. Copying the full prefix on every decoded token
        # makes Python policy checks superlinear near compression boundaries.
        token_ids = getattr(request, "all_token_ids", ())
        context = state.make_context(request.num_computed_tokens, token_ids=token_ids)
        return state.policy.add_tokens_decode(context)

    def validate_retention_plan(
        self, request: Request, plan: KVRetentionPlan
    ) -> tuple[list[KVCacheBlock], ...]:
        _, retained_blocks = self._validate_retention_plan(request, plan)
        return retained_blocks

    def commit_retention_plan(self, request: Request, plan: KVRetentionPlan) -> None:
        state, retained_blocks = self._validate_retention_plan(request, plan)
        retained = plan.retained_logical_blocks
        dropped = set(state.logical_block_to_blocks) - set(retained)
        for logical_block in dropped:
            del state.logical_block_to_blocks[logical_block]
        state.retained_logical_blocks = retained
        state.visible_token_count = plan.visible_token_count
        state.visible_blocks_by_group = retained_blocks
        state.materialized_segments = ()
        state.layout_epoch += 1
        state.pending_worker_update = True
        state.layout = self._make_layout(
            state=state,
            computed_token_count=request.num_computed_tokens,
            explicit_segments=plan.visible_segments,
        )
        if state.stats is not None:
            state.stats.layout_epoch = state.layout_epoch
            state.stats.retained_raw_tokens = state.visible_token_count
            state.stats.evicted_tokens += plan.evicted_token_count
            state.stats.layout_commits += 1
            state.stats.source_block_count = len(state.retained_logical_blocks)
            state.stats.target_block_count = 0

    def start_materialization(
        self,
        request: Request,
        intent: KVMaterializationIntent,
        kv_cache_manager: KVCacheManager,
    ) -> KVMaterializationJob:
        state = request.dynamic_kv_state
        if state is None or not state.enabled:
            raise ValueError("Cannot materialize KV for a non-dynamic request")
        if intent.request_id != request.request_id:
            raise ValueError("Materialization intent request_id mismatch")
        if intent.base_epoch != state.layout_epoch:
            raise ValueError(
                f"Stale materialization intent for request {request.request_id}: "
                f"intent epoch {intent.base_epoch}, current epoch {state.layout_epoch}"
            )
        if intent.commit_mode != state.config.commit_mode:
            raise ValueError(
                "Materialization intent commit_mode must match kv_memory.commit_mode"
            )
        if len(state.active_job_ids) >= state.config.max_inflight_jobs_per_request:
            raise ValueError("max_inflight_jobs_per_request exceeded")
        if (
            state.config.max_inflight_jobs_total is not None
            and len(self._jobs) >= state.config.max_inflight_jobs_total
        ):
            raise ValueError("max_inflight_jobs_total exceeded")

        source_logical_blocks = _logical_blocks_for_block_span(
            intent.source_span, state.block_size
        )
        max_source_tokens = state.config.max_uncommitted_source_tokens_per_request
        if max_source_tokens is not None:
            active_source_tokens = sum(
                self._jobs[job_id].job.source_span.length
                for job_id in state.active_job_ids
                if job_id in self._jobs
            )
            if active_source_tokens + intent.source_span.length > max_source_tokens:
                raise ValueError("max_uncommitted_source_tokens_per_request exceeded")
        source_blocks = state.raw_blocks_for_logical_blocks(source_logical_blocks)
        target_block_count = cdiv(intent.target_token_count, state.block_size)
        reserved_after = self._reserved_target_blocks + (
            target_block_count * len(source_blocks)
        )
        if (
            state.config.max_reserved_target_blocks is not None
            and reserved_after > state.config.max_reserved_target_blocks
        ):
            raise ValueError("max_reserved_target_blocks exceeded")

        use_worker_materializer = KVLayoutRegistry.has_worker_materializer(
            intent.producer_name
        )
        producer = (
            None
            if use_worker_materializer
            else self._get_producer(intent.producer_name)
        )
        target_blocks = kv_cache_manager.reserve_dynamic_blocks(target_block_count)
        self._reserved_target_blocks = reserved_after
        source_lease_acquired = False
        try:
            tail_refresh_plan = self._make_tail_refresh_plan(
                request=request,
                intent=intent,
                state=state,
                source_blocks=source_blocks,
                target_blocks=target_blocks,
            )
            kv_cache_manager.lease_dynamic_blocks(source_blocks)
            source_lease_acquired = True
            self._next_job_index += 1
            job_id = (
                f"{request.request_id}:kv-materialize:"
                f"{state.layout_epoch}:{self._next_job_index}"
            )
            job = KVMaterializationJob(
                job_id=job_id,
                request_id=request.request_id,
                base_epoch=state.layout_epoch,
                source_span=intent.source_span,
                source_spans=_physical_spans(source_blocks, intent.source_span.length),
                target_spans=_physical_spans(target_blocks, intent.target_token_count),
                target_token_count=intent.target_token_count,
                producer_name=intent.producer_name,
                producer_args=dict(intent.producer_args),
                commit_mode=intent.commit_mode,
                trigger_token_index=request.num_computed_tokens,
                request_instance_id=int(
                    getattr(request, "request_instance_id", self._next_job_index)
                ),
                retained_tail_span=LogicalTokenSpan(
                    intent.source_span.end, request.num_computed_tokens
                ),
                tail_refresh_mode=intent.tail_refresh_mode,
                policy_variant=state.config.policy_variant,
                pending_output_mode=state.config.pending_output_mode,
                max_compression_lag_tokens=state.config.max_compression_lag_tokens,
                preemption_mode=state.config.preemption_mode,
                preemption_error_code=state.config.preemption_error_code,
                tail_refresh_plan=tail_refresh_plan,
            )
            if producer is not None:
                if not producer.supports(job):
                    raise ValueError(
                        f"KV materialization producer {producer.name!r} does not "
                        f"support job {job.job_id}"
                    )
                submitted_job_ids = tuple(producer.submit((job,)))
                if submitted_job_ids and job.job_id not in submitted_job_ids:
                    raise ValueError(
                        f"KV materialization producer {producer.name!r} did not "
                        f"acknowledge job {job.job_id}"
                    )
        except Exception:
            if source_lease_acquired:
                kv_cache_manager.release_dynamic_blocks(source_blocks)
            kv_cache_manager.free_dynamic_reserved_blocks(target_blocks)
            self._reserved_target_blocks -= target_block_count * len(source_blocks)
            raise

        job_state = KVMaterializationJobState(
            job=job,
            source_logical_blocks=source_logical_blocks,
            source_blocks_by_group=source_blocks,
            target_blocks_by_group=target_blocks,
            use_worker_materializer=use_worker_materializer,
            worker_dispatched=not use_worker_materializer,
        )
        self._jobs[job.job_id] = job_state
        self._request_to_jobs[request.request_id].add(job.job_id)
        self._producer_to_jobs[job.producer_name].add(job.job_id)
        state.active_job_ids.add(job.job_id)
        if state.stats is not None:
            state.stats.source_block_count = len(state.retained_logical_blocks)
            state.stats.target_block_count += job_state.target_block_count
        return job

    def _make_tail_refresh_plan(
        self,
        *,
        request: Request,
        intent: KVMaterializationIntent,
        state: DynamicKVRequestState,
        source_blocks: tuple[tuple[KVCacheBlock, ...], ...],
        target_blocks: tuple[tuple[KVCacheBlock, ...], ...],
    ) -> KVTailRefreshPlan | None:
        if intent.tail_refresh_mode == "none":
            return None
        if intent.tail_refresh_mode != "required":
            raise ValueError(
                f"Unsupported KV tail refresh mode: {intent.tail_refresh_mode!r}"
            )
        if intent.commit_mode != "barrier":
            raise ValueError("required KV tail refresh needs barrier materialization")

        tail_logical_span = LogicalTokenSpan(
            intent.source_span.end, request.num_computed_tokens
        )
        proposed_rows, source_row_start = _replace_visible_block_rows_with_start(
            state.visible_blocks_by_group,
            source_blocks,
            target_blocks,
        )
        if (
            tail_logical_span.length > 0
            and intent.target_token_count % state.block_size
        ):
            raise ValueError(
                "required KV tail refresh needs block-aligned target_token_count "
                "when retained tail tokens remain; got "
                f"target_token_count={intent.target_token_count}, "
                f"block_size={state.block_size}"
            )
        compact_tail_start = source_row_start * state.block_size + int(
            intent.target_token_count
        )
        compact_tail_end = compact_tail_start + tail_logical_span.length
        max_visible_slots = max((len(row) for row in proposed_rows), default=0) * int(
            state.block_size
        )
        if compact_tail_end > max_visible_slots:
            raise ValueError(
                "required KV tail refresh span exceeds proposed visible block row: "
                f"kv_slot_span=({compact_tail_start}, {compact_tail_end}), "
                f"max_visible_slots={max_visible_slots}"
            )
        return KVTailRefreshPlan(
            logical_span=tail_logical_span,
            kv_slot_span=LogicalTokenSpan(compact_tail_start, compact_tail_end),
            block_ids_by_group=tuple(
                tuple(block.block_id for block in group) for group in proposed_rows
            ),
        )

    def take_pending_worker_commands(self) -> tuple[KVMaterializationJob, ...]:
        commands: list[KVMaterializationJob] = []
        for job_state in tuple(self._jobs.values()):
            if not job_state.use_worker_materializer or job_state.worker_dispatched:
                continue
            job_state.worker_dispatched = True
            commands.append(job_state.job)
        return tuple(commands)

    def has_worker_materialization_jobs(self) -> bool:
        """Return true while worker-owned materialization work is pending."""

        return any(job.use_worker_materializer for job in self._jobs.values())

    def has_blocking_worker_materialization_jobs(self) -> bool:
        """Return true for worker jobs that must serialize normal forwards.

        Barrier materialization and required tail refresh can rewrite the active
        model-runner row before the next sample. Overlap materialization without
        tail refresh writes only scheduler-reserved target blocks, so decoding can
        continue until request-local backpressure reaches the configured lag cap.
        """

        return any(
            job.use_worker_materializer
            and (
                job.job.commit_mode == "barrier"
                or job.job.tail_refresh_plan is not None
            )
            for job in self._jobs.values()
        )

    def handle_materialization_results(
        self,
        results: Sequence[KVMaterializationResult],
        requests: Mapping[str, Request],
        kv_cache_manager: KVCacheManager,
    ) -> tuple[str, ...]:
        failed_request_ids: list[str] = []
        for result in results:
            job_state = self._jobs.get(result.job_id)
            if job_state is None:
                continue
            if result.request_id != job_state.job.request_id:
                result = KVMaterializationResult(
                    job_id=result.job_id,
                    request_id=job_state.job.request_id,
                    status="failed",
                    error=(
                        "materialization result request_id mismatch: "
                        f"got {result.request_id!r}, expected "
                        f"{job_state.job.request_id!r}"
                    ),
                    completed_time_s=result.completed_time_s,
                )
            request = requests.get(job_state.job.request_id)
            if request is None or request.is_finished():
                self._cleanup_job_state(
                    job_state,
                    kv_cache_manager,
                    release_source_lease=True,
                    release_target_blocks=True,
                )
                continue
            if self._handle_materialization_result(
                request, result, job_state, kv_cache_manager
            ):
                failed_request_ids.append(request.request_id)
        return tuple(failed_request_ids)

    def poll_materialization_results(
        self,
        requests: Mapping[str, Request],
        kv_cache_manager: KVCacheManager,
    ) -> tuple[str, ...]:
        results: list[KVMaterializationResult] = []
        for producer_name, producer in tuple(self._producers.items()):
            if not self._producer_to_jobs.get(producer_name):
                continue
            try:
                results.extend(producer.poll())
            except Exception as exc:
                for job_id in tuple(self._producer_to_jobs[producer_name]):
                    job_state = self._jobs.get(job_id)
                    if job_state is None:
                        continue
                    results.append(
                        KVMaterializationResult(
                            job_id=job_id,
                            request_id=job_state.job.request_id,
                            status="failed",
                            error=f"producer poll failed: {exc}",
                        )
                    )

        return self.handle_materialization_results(
            tuple(results), requests, kv_cache_manager
        )

    def backpressure_decision(self, request: Request) -> KVBackpressureDecision:
        state = request.dynamic_kv_state
        if state is None or not state.enabled or not state.active_job_ids:
            return KVBackpressureDecision.none()
        active_jobs: list[tuple[str, KVMaterializationJobState, int]] = []
        for job_id in state.active_job_ids:
            job_state = self._jobs.get(job_id)
            if job_state is None:
                continue
            lag_tokens = max(
                0, request.num_computed_tokens - job_state.job.trigger_token_index
            )
            active_jobs.append((job_id, job_state, lag_tokens))
        if not active_jobs:
            return KVBackpressureDecision.none()

        max_job_id, _, max_lag_tokens = max(active_jobs, key=lambda item: item[2])
        if state.stats is not None:
            state.stats.current_compression_lag_tokens = max_lag_tokens
            state.stats.max_compression_lag_tokens = max(
                state.stats.max_compression_lag_tokens, max_lag_tokens
            )

        barrier_jobs = [
            item for item in active_jobs if item[1].job.commit_mode == "barrier"
        ]
        if barrier_jobs:
            job_id, _, lag_tokens = max(barrier_jobs, key=lambda item: item[2])
            return KVBackpressureDecision(
                should_block=True,
                should_fail=False,
                reason="barrier materialization pending",
                active_job_id=job_id,
                compression_lag_tokens=lag_tokens,
            )
        max_lag = state.config.max_compression_lag_tokens
        if max_lag is not None and max_lag_tokens >= max_lag:
            # The scheduler checks backpressure before assigning the next decode
            # token. Blocking only after lag exceeds the cap permits one extra
            # sampled token beyond the caller's nominal overlap-tail budget.
            return KVBackpressureDecision(
                should_block=state.config.backpressure_action == "stall",
                should_fail=state.config.backpressure_action == "fail",
                reason="max_compression_lag_tokens reached",
                active_job_id=max_job_id,
                compression_lag_tokens=max_lag_tokens,
            )
        return KVBackpressureDecision.none()

    def get_visible_token_count(self, request: Request) -> int:
        state = request.dynamic_kv_state
        if state is None or not state.enabled:
            return request.num_computed_tokens
        return state.visible_token_count

    def get_layout_epoch(self, request: Request) -> int:
        state = request.dynamic_kv_state
        if state is None or not state.enabled:
            return 0
        return state.layout_epoch

    def consume_pending_worker_update(self, request: Request) -> bool:
        state = request.dynamic_kv_state
        if state is None or not state.enabled or not state.pending_worker_update:
            return False
        state.pending_worker_update = False
        return True

    def take_events(self, request: Request) -> tuple[KVMaterializationEvent, ...]:
        if (state := request.dynamic_kv_state) is None:
            return ()
        events = tuple(state.events)
        state.events.clear()
        return events

    def _validate_retention_plan(
        self, request: Request, plan: KVRetentionPlan
    ) -> tuple[DynamicKVRequestState, tuple[list[KVCacheBlock], ...]]:
        state = request.dynamic_kv_state
        if state is None or not state.enabled:
            raise ValueError("Cannot commit dynamic KV plan for a non-dynamic request")
        if plan.request_id != request.request_id:
            raise ValueError("KV retention plan request_id mismatch")
        if plan.base_epoch != state.layout_epoch:
            raise ValueError(
                f"Stale KV retention plan for request {request.request_id}: "
                f"plan epoch {plan.base_epoch}, current epoch {state.layout_epoch}"
            )
        retained_blocks = state.retained_blocks_by_group(plan.retained_logical_blocks)
        # Validate the candidate virtual layout before scheduler mutates physical
        # KV rows. Bad custom policies should fail with raw KV still committed.
        state.layout.with_segments(
            epoch=state.layout_epoch + 1,
            logical_token_count=request.num_computed_tokens,
            visible_token_count=plan.visible_token_count,
            segments=plan.visible_segments,
        )
        return state, retained_blocks

    def _get_producer(self, producer_name: str) -> KVSegmentProducer:
        if (producer := self._producers.get(producer_name)) is not None:
            return producer
        producer = KVLayoutRegistry.get_producer(producer_name)
        self._producers[producer_name] = producer
        return producer

    def _handle_materialization_result(
        self,
        request: Request,
        result: KVMaterializationResult,
        job_state: KVMaterializationJobState,
        kv_cache_manager: KVCacheManager,
    ) -> bool:
        state = request.dynamic_kv_state
        if state is None or not state.enabled:
            self._cleanup_job_state(
                job_state,
                kv_cache_manager,
                release_source_lease=True,
                release_target_blocks=True,
            )
            return False
        stale = job_state.job.base_epoch != state.layout_epoch
        if stale:
            self._record_materialization_event(
                request,
                job_state,
                status=result.status,
                lifecycle_state="raw_retired",
                commit_token_index=None,
                completed_time_s=result.completed_time_s,
                error="stale materialization result",
                result=result,
            )
            state.active_job_ids.discard(job_state.job.job_id)
            if state.stats is not None:
                state.stats.target_block_count -= job_state.target_block_count
            self._cleanup_job_state(
                job_state,
                kv_cache_manager,
                release_source_lease=True,
                release_target_blocks=True,
            )
            return False
        if result.status != "success":
            lifecycle_state: KVJobLifecycleState = "raw_retired"
            self._record_materialization_event(
                request,
                job_state,
                status=result.status,
                lifecycle_state=lifecycle_state,
                commit_token_index=None,
                completed_time_s=result.completed_time_s,
                error=result.error,
                result=result,
            )
            state.active_job_ids.discard(job_state.job.job_id)
            if state.stats is not None:
                state.stats.target_block_count -= job_state.target_block_count
            self._cleanup_job_state(
                job_state,
                kv_cache_manager,
                release_source_lease=True,
                release_target_blocks=True,
            )
            if state.stats is not None:
                if result.status == "failed":
                    state.stats.failed_materialization_jobs += 1
                elif result.status == "cancelled":
                    state.stats.cancelled_materialization_jobs += 1
            return state.config.fail_on_materialization_error

        job_state.lifecycle_state = "materialized_ready"
        self._commit_materialized_job(request, result, job_state, kv_cache_manager)
        return False

    def _commit_materialized_job(
        self,
        request: Request,
        result: KVMaterializationResult,
        job_state: KVMaterializationJobState,
        kv_cache_manager: KVCacheManager,
    ) -> None:
        state = request.dynamic_kv_state
        if state is None:
            raise ValueError("Cannot commit materialization for cleared request state")
        new_rows = _replace_visible_block_rows(
            state.visible_blocks_by_group,
            job_state.source_blocks_by_group,
            job_state.target_blocks_by_group,
        )
        kv_cache_manager.replace_dynamic_blocks(request.request_id, new_rows)
        kv_cache_manager.release_dynamic_blocks(job_state.source_blocks_by_group)
        job_state.source_lease_released = True
        for logical_block in job_state.source_logical_blocks:
            state.logical_block_to_blocks.pop(logical_block, None)
        state.retained_logical_blocks = tuple(
            block
            for block in state.retained_logical_blocks
            if block not in set(job_state.source_logical_blocks)
        )
        state.visible_blocks_by_group = tuple(list(group) for group in new_rows)
        state.visible_token_count = (
            state.visible_token_count
            - job_state.job.source_span.length
            + job_state.job.target_token_count
        )
        producer_metadata = dict(result.producer_metadata)
        producer_metadata.update(
            _materialization_telemetry_metadata(
                job_state,
                result=result,
                commit_token_index=request.num_computed_tokens,
                completed_time_s=result.completed_time_s,
            )
        )
        materialized_segment = KVVisibleSegment(
            kind="materialized",
            logical_span=job_state.job.source_span,
            physical_token_count=job_state.job.target_token_count,
            physical_spans=job_state.job.target_spans,
            producer_name=job_state.job.producer_name,
            producer_metadata=producer_metadata,
        )
        state.materialized_segments = tuple(
            sorted(
                (*state.materialized_segments, materialized_segment),
                key=lambda segment: segment.logical_span.start,
            )
        )
        state.layout_epoch += 1
        state.pending_worker_update = True
        state.layout = self._make_layout(
            state=state,
            computed_token_count=request.num_computed_tokens,
        )
        lag_tokens = max(
            0, request.num_computed_tokens - job_state.job.trigger_token_index
        )
        state.active_job_ids.discard(job_state.job.job_id)
        if state.stats is not None:
            state.stats.layout_epoch = state.layout_epoch
            state.stats.retained_raw_tokens = _raw_visible_token_count(
                state.retained_logical_blocks,
                request.num_computed_tokens,
                state.block_size,
            )
            state.stats.materialized_tokens += job_state.job.target_token_count
            state.stats.evicted_tokens += max(
                0, job_state.job.source_span.length - job_state.job.target_token_count
            )
            state.stats.layout_commits += 1
            state.stats.current_compression_lag_tokens = lag_tokens
            state.stats.max_compression_lag_tokens = max(
                state.stats.max_compression_lag_tokens, lag_tokens
            )
            state.stats.target_block_count -= job_state.target_block_count
            state.stats.source_block_count = len(state.retained_logical_blocks)
        self._reserved_target_blocks -= job_state.target_block_count
        self._record_materialization_event(
            request,
            job_state,
            status="success",
            lifecycle_state="committed",
            commit_token_index=request.num_computed_tokens,
            completed_time_s=result.completed_time_s,
            error=None,
            result=result,
        )
        self._cleanup_job_state(
            job_state,
            kv_cache_manager,
            release_source_lease=False,
            release_target_blocks=False,
        )

    def _cleanup_job_state(
        self,
        job_state: KVMaterializationJobState,
        kv_cache_manager: KVCacheManager,
        *,
        release_source_lease: bool,
        release_target_blocks: bool,
    ) -> None:
        job = job_state.job
        if release_source_lease and not job_state.source_lease_released:
            kv_cache_manager.release_dynamic_blocks(job_state.source_blocks_by_group)
            job_state.source_lease_released = True
        if release_target_blocks and not job_state.target_released:
            kv_cache_manager.free_dynamic_reserved_blocks(
                job_state.target_blocks_by_group
            )
            job_state.target_released = True
            self._reserved_target_blocks -= job_state.target_block_count
        self._jobs.pop(job.job_id, None)
        self._request_to_jobs[job.request_id].discard(job.job_id)
        self._producer_to_jobs[job.producer_name].discard(job.job_id)
        if not self._request_to_jobs[job.request_id]:
            self._request_to_jobs.pop(job.request_id, None)
        if not self._producer_to_jobs[job.producer_name]:
            self._producer_to_jobs.pop(job.producer_name, None)

    def _record_materialization_event(
        self,
        request: Request,
        job_state: KVMaterializationJobState,
        *,
        status: str,
        lifecycle_state: KVJobLifecycleState,
        commit_token_index: int | None,
        completed_time_s: float,
        error: str | None,
        result: KVMaterializationResult | None = None,
    ) -> None:
        state = request.dynamic_kv_state
        if state is None:
            return
        job = job_state.job
        telemetry = _materialization_telemetry_metadata(
            job_state,
            result=result,
            commit_token_index=commit_token_index,
            completed_time_s=completed_time_s,
        )
        perf = result.performance_stats if result is not None else None
        state.events.append(
            KVMaterializationEvent(
                job_id=job.job_id,
                request_id=job.request_id,
                producer_name=job.producer_name,
                source_span=job.source_span,
                target_token_count=job.target_token_count,
                trigger_token_index=job.trigger_token_index,
                commit_token_index=commit_token_index,
                latency_ms=_float_or_none(
                    telemetry["vllm_dynamic_kv_scheduler_latency_ms"]
                ),
                status=status,  # type: ignore[arg-type]
                lifecycle_state=lifecycle_state,
                queue_wait_ms=None if perf is None else perf.queue_wait_ms,
                materialize_ms=None if perf is None else perf.materialize_ms,
                tail_refresh_ms=None if perf is None else perf.tail_refresh_ms,
                write_ms=None if perf is None else perf.write_ms,
                total_worker_ms=None if perf is None else perf.total_worker_ms,
                worker_tokens_per_second=(
                    None if perf is None else perf.tokens_per_second
                ),
                tail_generation_token_count=int(
                    telemetry["vllm_dynamic_kv_tail_generation_token_count"]
                ),
                tail_schedule_ms=_float_or_none(
                    telemetry["vllm_dynamic_kv_tail_schedule_ms"]
                ),
                tail_overlap_window_ms=_float_or_none(
                    telemetry["vllm_dynamic_kv_tail_overlap_window_ms"]
                ),
                commit_lag_tokens=_int_or_none(
                    telemetry["vllm_dynamic_kv_commit_lag_tokens"]
                ),
                error=error,
            )
        )
        _append_scheduler_metrics_jsonl(
            job_state,
            result=result,
            status=status,
            lifecycle_state=lifecycle_state,
            commit_token_index=commit_token_index,
            completed_time_s=completed_time_s,
            error=error,
            telemetry=telemetry,
        )

    def _record_tail_generation_schedule(
        self,
        *,
        state: DynamicKVRequestState,
        old_computed_token_count: int,
        new_computed_token_count: int,
    ) -> None:
        now_s: float | None = None
        for job_id in tuple(state.active_job_ids):
            job_state = self._jobs.get(job_id)
            if job_state is None:
                continue
            scheduled_tail_tokens = max(
                0,
                new_computed_token_count
                - max(old_computed_token_count, job_state.job.trigger_token_index),
            )
            if scheduled_tail_tokens <= 0:
                continue
            if now_s is None:
                now_s = time.monotonic()
            job_state.tail_generation_token_count += scheduled_tail_tokens
            if job_state.tail_generation_start_s is None:
                job_state.tail_generation_start_s = now_s
            job_state.tail_generation_end_s = now_s

    def _register_new_logical_blocks(
        self,
        *,
        state: DynamicKVRequestState,
        old_computed_token_count: int,
        new_computed_token_count: int,
        current_blocks: KVCacheBlocks,
    ) -> None:
        missing_blocks = [
            block
            for block in _logical_blocks_for_range(
                old_computed_token_count,
                new_computed_token_count,
                state.block_size,
            )
            if block not in state.logical_block_to_blocks
        ]
        if not missing_blocks:
            return

        blocks_by_group = current_blocks.blocks
        if state.visible_token_count % state.block_size != 0:
            # A compressed materialized segment can leave the next raw logical
            # block starting in the middle of a physical KV row. The first
            # implementation only leases/replaces whole source blocks, so keep
            # such raw blocks out of the retained-source map instead of
            # registering a row that would also contain materialized tokens.
            return
        physical_start = cdiv(state.visible_token_count, state.block_size)
        for offset, logical_block in enumerate(missing_blocks):
            physical_index = physical_start + offset
            try:
                state.logical_block_to_blocks[logical_block] = tuple(
                    group[physical_index] for group in blocks_by_group
                )
            except IndexError as exc:
                raise ValueError(
                    "KV cache block mapping drifted while registering dynamic "
                    f"logical block {logical_block} for request {state.request_id}"
                ) from exc

    def _make_layout(
        self,
        *,
        state: DynamicKVRequestState,
        computed_token_count: int,
        explicit_segments: tuple[KVVisibleSegment, ...] | None = None,
    ) -> VirtualBlockTable:
        segments = explicit_segments
        if segments is None:
            segments = _segments_from_state(state, computed_token_count)
        return state.layout.with_segments(
            epoch=state.layout_epoch,
            logical_token_count=computed_token_count,
            visible_token_count=state.visible_token_count,
            segments=segments,
        )


def _materialization_telemetry_metadata(
    job_state: KVMaterializationJobState,
    *,
    result: KVMaterializationResult | None,
    commit_token_index: int | None,
    completed_time_s: float,
) -> dict[str, object]:
    job = job_state.job
    perf = result.performance_stats if result is not None else None
    return {
        "vllm_dynamic_kv_scheduler_latency_ms": max(
            0.0, (completed_time_s - job.trigger_time_s) * 1000.0
        ),
        "vllm_dynamic_kv_queue_wait_ms": None if perf is None else perf.queue_wait_ms,
        "vllm_dynamic_kv_worker_materialize_ms": (
            None if perf is None else perf.materialize_ms
        ),
        "vllm_dynamic_kv_tail_refresh_ms": (
            None if perf is None else perf.tail_refresh_ms
        ),
        "vllm_dynamic_kv_write_ms": None if perf is None else perf.write_ms,
        "vllm_dynamic_kv_worker_total_ms": (
            None if perf is None else perf.total_worker_ms
        ),
        "vllm_dynamic_kv_worker_tokens_per_second": (
            None if perf is None else perf.tokens_per_second
        ),
        "vllm_dynamic_kv_tail_generation_token_count": int(
            job_state.tail_generation_token_count
        ),
        "vllm_dynamic_kv_tail_schedule_ms": _tail_schedule_ms(job_state),
        "vllm_dynamic_kv_tail_overlap_window_ms": _tail_overlap_window_ms(
            job_state, completed_time_s
        ),
        "vllm_dynamic_kv_commit_lag_tokens": (
            None
            if commit_token_index is None
            else max(0, int(commit_token_index) - int(job.trigger_token_index))
        ),
    }


def _append_scheduler_metrics_jsonl(
    job_state: KVMaterializationJobState,
    *,
    result: KVMaterializationResult | None,
    status: str,
    lifecycle_state: KVJobLifecycleState,
    commit_token_index: int | None,
    completed_time_s: float,
    error: str | None,
    telemetry: Mapping[str, object],
) -> None:
    job = job_state.job
    metrics_path = job.producer_args.get("metrics_jsonl_path")
    if not isinstance(metrics_path, str) or not metrics_path:
        return
    row = {
        "event": "vllm_dynamic_kv_materialization_result",
        "request_id": job.request_id,
        "job_id": job.job_id,
        "producer_name": job.producer_name,
        "status": status,
        "lifecycle_state": lifecycle_state,
        "commit_mode": job.commit_mode,
        "source_logical_start": int(job.source_span.start),
        "source_logical_end": int(job.source_span.end),
        "source_token_count": int(job.source_span.length),
        "target_token_count": int(job.target_token_count),
        "trigger_token_index": int(job.trigger_token_index),
        "commit_token_index": commit_token_index,
        "completed_time_s": float(completed_time_s),
        "error": error,
        **dict(telemetry),
    }
    if result is not None and result.producer_metadata:
        row["producer_metadata"] = dict(result.producer_metadata)
    try:
        path = Path(metrics_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    except Exception:
        logger.exception(
            "Failed to append dynamic KV scheduler telemetry for job %s to %s",
            job.job_id,
            metrics_path,
        )


def _tail_schedule_ms(job_state: KVMaterializationJobState) -> float | None:
    if (
        job_state.tail_generation_start_s is None
        or job_state.tail_generation_end_s is None
    ):
        return None
    return max(
        0.0,
        (job_state.tail_generation_end_s - job_state.tail_generation_start_s) * 1000.0,
    )


def _tail_overlap_window_ms(
    job_state: KVMaterializationJobState, completed_time_s: float
) -> float | None:
    if job_state.tail_generation_start_s is None:
        return None
    return max(0.0, (completed_time_s - job_state.tail_generation_start_s) * 1000.0)


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _int_or_none(value: object) -> int | None:
    if value is None:
        return None
    return int(value)
