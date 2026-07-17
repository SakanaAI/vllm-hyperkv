# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Scheduler integration tests for experimental dynamic KV layouts.

Key contracts:
- Unsupported feature combinations fail before scheduler state is mutated.
- Raw-retention commits are propagated as worker row replacements with compact
  visible-token counts.
- Backpressure stalls only affected running requests.
"""

from __future__ import annotations

from collections.abc import Iterable
from uuid import uuid4

import pytest

from tests.v1.core.utils import EOS_TOKEN_ID, create_scheduler
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_layout.interfaces import (
    KVBackpressureDecision,
    KVPolicyContext,
    KVRetentionPlan,
    KVVisibleSegment,
    LogicalTokenSpan,
)
from vllm.v1.kv_layout.registry import KVLayoutRegistry
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

_NONE_HASH_INITIALIZED = False


def _make_dynamic_request(
    request_id: str = "dyn",
    *,
    prompt_tokens: int = 8,
    block_size: int = 4,
    max_tokens: int = 32,
    policy: str = "prompt_sliding_tail",
    policy_args: dict[str, object] | None = None,
) -> Request:
    global _NONE_HASH_INITIALIZED
    if not _NONE_HASH_INITIALIZED:
        init_none_hash(sha256)
        _NONE_HASH_INITIALIZED = True

    sampling_params = SamplingParams(
        ignore_eos=True,
        max_tokens=max_tokens,
        extra_args={
            "kv_memory": {
                "policy": policy,
                "policy_args": policy_args or {"tail_tokens": 4},
            }
        },
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=request_id,
        prompt_token_ids=[7] * prompt_tokens,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


def _model_output(req_ids: Iterable[str], token: int) -> ModelRunnerOutput:
    req_id_list = list(req_ids)
    return ModelRunnerOutput(
        req_ids=req_id_list,
        req_id_to_index={req_id: idx for idx, req_id in enumerate(req_id_list)},
        sampled_token_ids=[[token] for _ in req_id_list],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _advance_with_sampled_tokens(
    scheduler, output, req_ids: Iterable[str], token: int
) -> None:
    scheduler.update_from_output(output, _model_output(req_ids, token))


def test_dynamic_kv_rejects_prefix_caching_before_state_mutation() -> None:
    scheduler = create_scheduler(enable_prefix_caching=True, block_size=4)
    request = _make_dynamic_request(block_size=4)

    with pytest.raises(ValueError, match="prefix caching"):
        scheduler.add_request(request)

    assert request.request_id not in scheduler.requests
    assert request.dynamic_kv_state is None


def test_prompt_sliding_tail_commit_is_sent_as_layout_replacement() -> None:
    block_size = 4
    scheduler = create_scheduler(
        max_num_batched_tokens=64,
        block_size=block_size,
        num_blocks=64,
    )
    request = _make_dynamic_request(
        prompt_tokens=8,
        block_size=block_size,
        policy_args={"tail_tokens": 4},
    )
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.scheduled_new_reqs[0].req_id == request.request_id
    assert request.dynamic_kv_state is not None

    # The first sampled token comes from the prefill step. Retention can only
    # start once the scheduler has computed generated tokens on later steps.
    for token in range(12):
        _advance_with_sampled_tokens(
            scheduler, output, [request.request_id], token + 100
        )
        output = scheduler.schedule()
        if request.request_id in output.scheduled_cached_reqs.layout_replaced_req_ids:
            break
    else:
        pytest.fail("dynamic KV retention did not reach a layout replacement")

    cached = output.scheduled_cached_reqs
    assert cached.req_ids == [request.request_id]
    assert cached.layout_replaced_req_ids == {request.request_id}
    assert cached.kv_visible_tokens is not None
    assert cached.kv_layout_epochs is not None
    assert cached.kv_visible_tokens[0] < cached.num_computed_tokens[0]
    assert cached.kv_layout_epochs[0] == request.dynamic_kv_state.layout_epoch
    assert cached.new_block_ids[0] is not None
    expected_visible_blocks = (
        cached.kv_visible_tokens[0]
        + output.num_scheduled_tokens[request.request_id]
        + block_size
        - 1
    ) // block_size
    assert len(cached.new_block_ids[0][0]) == expected_visible_blocks


def test_bad_retention_plan_fails_request_without_scheduler_crash() -> None:
    policy_name = f"bad_retention_{uuid4().hex}"

    class BadRetentionPolicy:
        name = policy_name

        def __init__(self, policy_args: dict[str, object] | None = None) -> None:
            del policy_args

        def add_tokens_prefill(
            self, context: KVPolicyContext
        ) -> KVRetentionPlan | None:
            del context
            return None

        def add_tokens_decode(self, context: KVPolicyContext) -> KVRetentionPlan:
            return KVRetentionPlan(
                request_id=context.request_id,
                base_epoch=context.layout_epoch,
                retained_logical_blocks=(0,),
                visible_segments=(
                    KVVisibleSegment(
                        kind="raw",
                        logical_span=LogicalTokenSpan(0, context.block_size),
                        physical_token_count=context.block_size,
                    ),
                ),
                visible_token_count=context.block_size * 2,
                evicted_token_count=context.block_size,
                reason="bad-custom-policy",
            )

    KVLayoutRegistry.register_policy(policy_name, BadRetentionPolicy)
    scheduler = create_scheduler(max_num_batched_tokens=64, block_size=4)
    request = _make_dynamic_request(
        prompt_tokens=8,
        block_size=4,
        policy=policy_name,
        policy_args={},
    )
    scheduler.add_request(request)

    output = scheduler.schedule()
    _advance_with_sampled_tokens(scheduler, output, [request.request_id], token=101)
    output = scheduler.schedule()

    scheduler.update_from_output(output, _model_output([request.request_id], token=102))

    assert request.request_id not in scheduler.requests
    assert request.dynamic_kv_state is None


def test_blocking_worker_materialization_globally_stalls_token_scheduling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = create_scheduler(max_num_batched_tokens=16, block_size=4)
    first = _make_dynamic_request("first", prompt_tokens=4, block_size=4)
    second = _make_dynamic_request("second", prompt_tokens=4, block_size=4)
    scheduler.add_request(first)
    scheduler.add_request(second)

    output = scheduler.schedule()
    _advance_with_sampled_tokens(
        scheduler, output, [first.request_id, second.request_id], token=199
    )
    monkeypatch.setattr(
        scheduler.dynamic_kv_layout_manager,
        "has_blocking_worker_materialization_jobs",
        lambda: True,
    )

    output = scheduler.schedule()

    assert output.total_num_scheduled_tokens == 0
    assert output.num_scheduled_tokens == {}
    assert first in scheduler.running
    assert second in scheduler.running


def test_dynamic_kv_backpressure_stalls_only_affected_running_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = create_scheduler(max_num_batched_tokens=16, block_size=4)
    blocked = _make_dynamic_request("blocked", prompt_tokens=4, block_size=4)
    runnable = _make_dynamic_request("runnable", prompt_tokens=4, block_size=4)
    scheduler.add_request(blocked)
    scheduler.add_request(runnable)

    output = scheduler.schedule()
    _advance_with_sampled_tokens(
        scheduler, output, [blocked.request_id, runnable.request_id], token=200
    )

    def decide(request: Request) -> KVBackpressureDecision:
        if request.request_id == blocked.request_id:
            return KVBackpressureDecision(
                should_block=True,
                should_fail=False,
                reason="unit-test barrier",
            )
        return KVBackpressureDecision.none()

    monkeypatch.setattr(
        scheduler.dynamic_kv_layout_manager,
        "backpressure_decision",
        decide,
    )

    output = scheduler.schedule()

    assert blocked.request_id not in output.num_scheduled_tokens
    assert output.num_scheduled_tokens[runnable.request_id] == 1
    assert blocked in scheduler.running
    assert runnable in scheduler.running
