# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for built-in block-granular dynamic KV policies.

Key contracts:
- Prompt-anchor blocks are retained even when generated KV is truncated.
- Periodic truncation emits plans only on configured generated-token boundaries.
"""

import pytest

from vllm.v1.kv_layout.interfaces import KVPolicyContext
from vllm.v1.kv_layout.policies import (
    DynamicNoopCachePolicy,
    PeriodicRawTruncationPolicy,
    PromptSlidingTailPolicy,
)


def _context(
    *,
    prompt_tokens: int = 5,
    computed_tokens: int = 16,
    retained_blocks: tuple[int, ...] = (0, 1, 2, 3),
) -> KVPolicyContext:
    return KVPolicyContext(
        request_id="req",
        prompt_token_count=prompt_tokens,
        computed_token_count=computed_tokens,
        block_size=4,
        layout_epoch=0,
        retained_logical_blocks=retained_blocks,
        visible_token_count=computed_tokens,
    )


def test_dynamic_noop_policy_never_emits_plan() -> None:
    policy = DynamicNoopCachePolicy()

    assert policy.add_tokens_prefill(_context()) is None
    assert policy.add_tokens_decode(_context()) is None


def test_dynamic_noop_rejects_args() -> None:
    with pytest.raises(ValueError, match="dynamic_noop"):
        DynamicNoopCachePolicy({"tail_tokens": 4})


def test_prompt_sliding_tail_keeps_prompt_anchor_blocks() -> None:
    policy = PromptSlidingTailPolicy({"tail_tokens": 4})

    plan = policy.add_tokens_decode(_context())

    assert plan is not None
    # Prompt length 5 anchors blocks 0 and 1. The 4-token generated tail at
    # logical [12:16) keeps block 3. Block 2 is evicted.
    assert plan.retained_logical_blocks == (0, 1, 3)
    assert plan.visible_token_count == 12
    assert plan.evicted_token_count == 4
    spans = [(s.logical_span.start, s.logical_span.end) for s in plan.visible_segments]
    assert spans == [(0, 8), (12, 16)]


def test_prompt_sliding_tail_noops_when_selection_is_unchanged() -> None:
    policy = PromptSlidingTailPolicy({"tail_tokens": 16})

    assert policy.add_tokens_decode(_context()) is None


@pytest.mark.parametrize("generated_tokens", [3, 5, 7])
def test_periodic_raw_truncation_waits_for_trigger(generated_tokens: int) -> None:
    policy = PeriodicRawTruncationPolicy({"tail_tokens": 4, "trigger_tokens": 4})

    plan = policy.add_tokens_decode(
        _context(computed_tokens=5 + generated_tokens, retained_blocks=(0, 1, 2))
    )

    assert plan is None


def test_periodic_raw_truncation_emits_at_trigger_boundary() -> None:
    policy = PeriodicRawTruncationPolicy({"tail_tokens": 4, "trigger_tokens": 8})

    plan = policy.add_tokens_decode(
        _context(computed_tokens=21, retained_blocks=(0, 1, 2, 3, 4, 5))
    )

    assert plan is not None
    assert plan.reason == "periodic_raw_truncation"
    assert plan.retained_logical_blocks == (0, 1, 4, 5)


@pytest.mark.parametrize(
    "policy_cls",
    [PromptSlidingTailPolicy, PeriodicRawTruncationPolicy],
)
def test_prompt_anchor_mode_is_explicit(policy_cls: type) -> None:
    args = {"tail_tokens": 4, "anchor_prompt_tokens": 2}
    if policy_cls is PeriodicRawTruncationPolicy:
        args["trigger_tokens"] = 8

    with pytest.raises(ValueError, match="anchor_prompt_tokens"):
        policy_cls(args)
