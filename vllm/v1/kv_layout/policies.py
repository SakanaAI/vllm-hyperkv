# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Built-in dynamic KV cache policies.

Owns:
- No-op policy behavior.
- Prompt-anchor plus generated-tail raw-retention baselines.

Does not own:
- Allocation, freeing, leases, or block-table mutation.
- HyperKV-specific policy logic.

Key contracts:
- Built-in retention policies keep raw prompt-anchor blocks.
- Retention is block-granular and rounds outward to whole KV blocks.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_layout.interfaces import (
    KVPolicyContext,
    KVPolicyDecision,
    KVRetentionPlan,
    KVVisibleSegment,
    LogicalTokenSpan,
)


class CachePolicy(Protocol):
    name: str

    def add_tokens_prefill(
        self, context: KVPolicyContext
    ) -> KVPolicyDecision | None: ...

    def add_tokens_decode(
        self, context: KVPolicyContext
    ) -> KVPolicyDecision | None: ...


class NoopCachePolicy:
    name = "none"

    def __init__(self, policy_args: Mapping[str, object] | None = None) -> None:
        if policy_args:
            raise ValueError("`none` policy does not accept policy_args")

    def add_tokens_prefill(self, context: KVPolicyContext) -> KVRetentionPlan | None:
        return None

    def add_tokens_decode(self, context: KVPolicyContext) -> KVRetentionPlan | None:
        return None


class DynamicNoopCachePolicy:
    """Enabled dynamic-KV request that never mutates the cache layout.

    This isolates dynamic-KV admission, scheduler bookkeeping, worker visible-KV
    cursor handling, and generated-token tracking from actual retention or
    materialization work. It is intended for throughput baselines, not serving.
    """

    name = "dynamic_noop"

    def __init__(self, policy_args: Mapping[str, object] | None = None) -> None:
        if policy_args:
            raise ValueError("`dynamic_noop` policy does not accept policy_args")

    def add_tokens_prefill(self, context: KVPolicyContext) -> KVRetentionPlan | None:
        return None

    def add_tokens_decode(self, context: KVPolicyContext) -> KVRetentionPlan | None:
        return None


class PromptSlidingTailPolicy:
    name = "prompt_sliding_tail"

    def __init__(self, policy_args: Mapping[str, object] | None = None) -> None:
        policy_args = policy_args or {}
        self.tail_tokens = _positive_int(policy_args, "tail_tokens")
        anchor_prompt_tokens = policy_args.get("anchor_prompt_tokens", "all")
        if anchor_prompt_tokens != "all":
            raise ValueError(
                "prompt_sliding_tail currently supports only anchor_prompt_tokens='all'"
            )

    def add_tokens_prefill(self, context: KVPolicyContext) -> KVRetentionPlan | None:
        return None

    def add_tokens_decode(self, context: KVPolicyContext) -> KVRetentionPlan | None:
        return _make_prompt_tail_plan(
            context=context,
            tail_tokens=self.tail_tokens,
            reason="prompt_sliding_tail",
        )


class PeriodicRawTruncationPolicy:
    name = "periodic_raw_truncation"

    def __init__(self, policy_args: Mapping[str, object] | None = None) -> None:
        policy_args = policy_args or {}
        self.tail_tokens = _positive_int(policy_args, "tail_tokens")
        self.trigger_tokens = _positive_int(policy_args, "trigger_tokens")
        anchor_prompt_tokens = policy_args.get("anchor_prompt_tokens", "all")
        if anchor_prompt_tokens != "all":
            raise ValueError(
                "periodic_raw_truncation currently supports only "
                "anchor_prompt_tokens='all'"
            )

    def add_tokens_prefill(self, context: KVPolicyContext) -> KVRetentionPlan | None:
        return None

    def add_tokens_decode(self, context: KVPolicyContext) -> KVRetentionPlan | None:
        generated = context.computed_generated_tokens
        if generated == 0 or generated % self.trigger_tokens != 0:
            return None
        return _make_prompt_tail_plan(
            context=context,
            tail_tokens=self.tail_tokens,
            reason="periodic_raw_truncation",
        )


def _positive_int(policy_args: Mapping[str, object], key: str) -> int:
    value = policy_args.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"`policy_args.{key}` must be a positive integer")
    return value


def _make_prompt_tail_plan(
    context: KVPolicyContext,
    tail_tokens: int,
    reason: str,
) -> KVRetentionPlan | None:
    computed = context.computed_token_count
    if computed <= 0:
        return None

    block_size = context.block_size
    prompt_anchor_blocks = cdiv(context.prompt_token_count, block_size)
    prompt_anchor_end = min(prompt_anchor_blocks * block_size, computed)

    # The baseline applies to generated KV only. If the prompt ends inside a
    # block, the whole prompt-anchor block is retained, including any early
    # generated tokens that share that block. This prevents partial-block KV
    # copies in the first implementation.
    tail_start = max(prompt_anchor_end, computed - tail_tokens)
    tail_start = (tail_start // block_size) * block_size

    selected_blocks: set[int] = set(range(prompt_anchor_blocks))
    tail_end_block = cdiv(computed, block_size)
    selected_blocks.update(range(tail_start // block_size, tail_end_block))
    selected = tuple(
        sorted(block for block in selected_blocks if block < tail_end_block)
    )

    if selected == context.retained_logical_blocks:
        return None

    visible_token_count = _visible_token_count(selected, computed, block_size)
    evicted_token_count = max(computed - visible_token_count, 0)
    rounded_token_count = max(visible_token_count - context.prompt_token_count, 0)
    segments = _segments_from_blocks(selected, computed, block_size)
    return KVRetentionPlan(
        request_id=context.request_id,
        base_epoch=context.layout_epoch,
        retained_logical_blocks=selected,
        visible_segments=segments,
        visible_token_count=visible_token_count,
        evicted_token_count=evicted_token_count,
        rounded_token_count=rounded_token_count,
        reason=reason,
    )


def _visible_token_count(
    logical_blocks: tuple[int, ...], computed_token_count: int, block_size: int
) -> int:
    total = 0
    for block_index in logical_blocks:
        block_start = block_index * block_size
        total += max(0, min(block_size, computed_token_count - block_start))
    return total


def _segments_from_blocks(
    logical_blocks: tuple[int, ...], computed_token_count: int, block_size: int
) -> tuple[KVVisibleSegment, ...]:
    if not logical_blocks:
        return ()

    segments: list[KVVisibleSegment] = []
    start_block = prev_block = logical_blocks[0]
    for block in logical_blocks[1:]:
        if block == prev_block + 1:
            prev_block = block
            continue
        segments.append(
            _segment(start_block, prev_block, computed_token_count, block_size)
        )
        start_block = prev_block = block
    segments.append(_segment(start_block, prev_block, computed_token_count, block_size))
    return tuple(segments)


def _segment(
    start_block: int, end_block: int, computed_token_count: int, block_size: int
) -> KVVisibleSegment:
    logical_start = start_block * block_size
    logical_end = min((end_block + 1) * block_size, computed_token_count)
    physical_tokens = logical_end - logical_start
    return KVVisibleSegment(
        kind="raw",
        logical_span=LogicalTokenSpan(logical_start, logical_end),
        physical_token_count=physical_tokens,
    )
