# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-granular helpers for dynamic KV layout accounting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_layout.interfaces import (
    KVVisibleSegment,
    LogicalTokenSpan,
    PhysicalKVSpan,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_layout.manager import DynamicKVRequestState

def _logical_blocks_for_range(start: int, end: int, block_size: int) -> tuple[int, ...]:
    if end <= start:
        return ()
    first = start // block_size
    last_exclusive = (end + block_size - 1) // block_size
    return tuple(range(first, last_exclusive))


def _logical_blocks_for_block_span(
    span: LogicalTokenSpan, block_size: int
) -> tuple[int, ...]:
    if span.start % block_size != 0 or span.end % block_size != 0:
        raise ValueError(
            "KV materialization source_span must be block-aligned in the first "
            "implementation"
        )
    return tuple(range(span.start // block_size, span.end // block_size))


def _copy_visible_blocks(
    blocks_by_group: tuple[Sequence[KVCacheBlock], ...],
    visible_token_count: int,
    block_size: int,
) -> tuple[list[KVCacheBlock], ...]:
    visible_block_count = cdiv(visible_token_count, block_size)
    return tuple(list(group[:visible_block_count]) for group in blocks_by_group)


def _physical_spans(
    blocks_by_group: tuple[Sequence[KVCacheBlock], ...], token_count: int
) -> tuple[PhysicalKVSpan, ...]:
    return tuple(
        PhysicalKVSpan(
            kv_cache_group_id=group_id,
            block_ids=tuple(block.block_id for block in blocks),
            token_count=token_count,
        )
        for group_id, blocks in enumerate(blocks_by_group)
    )


def _replace_visible_block_rows(
    visible_rows: tuple[Sequence[KVCacheBlock], ...],
    source_rows: tuple[Sequence[KVCacheBlock], ...],
    target_rows: tuple[Sequence[KVCacheBlock], ...],
) -> tuple[list[KVCacheBlock], ...]:
    replaced, _start = _replace_visible_block_rows_with_start(
        visible_rows, source_rows, target_rows
    )
    return replaced


def _replace_visible_block_rows_with_start(
    visible_rows: tuple[Sequence[KVCacheBlock], ...],
    source_rows: tuple[Sequence[KVCacheBlock], ...],
    target_rows: tuple[Sequence[KVCacheBlock], ...],
) -> tuple[tuple[list[KVCacheBlock], ...], int]:
    if not (len(visible_rows) == len(source_rows) == len(target_rows)):
        raise ValueError("KV materialization row group count mismatch")
    replaced: list[list[KVCacheBlock]] = []
    expected_start: int | None = None
    for group_id, (visible, source, target) in enumerate(
        zip(visible_rows, source_rows, target_rows)
    ):
        start = _find_block_subsequence(visible, source)
        if start is None:
            raise ValueError(
                f"Materialization source blocks are not visible in group {group_id}"
            )
        if expected_start is None:
            expected_start = start
        elif expected_start != start:
            raise ValueError("Materialization source rows are not aligned by group")
        end = start + len(source)
        replaced.append([*visible[:start], *target, *visible[end:]])
    if expected_start is None:
        raise ValueError("Materialization source rows must be non-empty")
    return tuple(replaced), expected_start


def _find_block_subsequence(
    row: Sequence[KVCacheBlock], subsequence: Sequence[KVCacheBlock]
) -> int | None:
    if not subsequence or len(subsequence) > len(row):
        return None
    last_start = len(row) - len(subsequence)
    for start in range(last_start + 1):
        if all(
            row[start + offset] is block
            for offset, block in enumerate(subsequence)
        ):
            return start
    return None


def _segments_from_state(
    state: DynamicKVRequestState,
    computed_token_count: int,
) -> tuple[KVVisibleSegment, ...]:
    raw_segments = _segments_from_blocks(
        state.retained_logical_blocks, computed_token_count, state.block_size
    )
    return tuple(
        sorted(
            (*state.materialized_segments, *raw_segments),
            key=lambda segment: segment.logical_span.start,
        )
    )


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
    return KVVisibleSegment(
        kind="raw",
        logical_span=LogicalTokenSpan(logical_start, logical_end),
        physical_token_count=logical_end - logical_start,
    )


def _raw_visible_token_count(
    logical_blocks: tuple[int, ...], computed_token_count: int, block_size: int
) -> int:
    total = 0
    for block_index in logical_blocks:
        block_start = block_index * block_size
        total += max(0, min(block_size, computed_token_count - block_start))
    return total
