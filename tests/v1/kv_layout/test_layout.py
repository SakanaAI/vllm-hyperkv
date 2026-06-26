# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for committed virtual KV layout validation.

Key contracts:
- Virtual layouts are ordered logical-token views with physical token counts.
- Impossible or overlapping layouts fail before worker block rows are rewritten.
"""

import pytest

from vllm.v1.kv_layout.interfaces import KVVisibleSegment, LogicalTokenSpan
from vllm.v1.kv_layout.layout import VirtualBlockTable


def _segment(
    start: int, end: int, physical_tokens: int | None = None
) -> KVVisibleSegment:
    if physical_tokens is None:
        physical_tokens = end - start
    return KVVisibleSegment(
        kind="raw",
        logical_span=LogicalTokenSpan(start, end),
        physical_token_count=physical_tokens,
    )


def test_virtual_block_table_accepts_disjoint_visible_segments() -> None:
    table = VirtualBlockTable(
        request_id="req",
        epoch=2,
        logical_token_count=16,
        visible_token_count=12,
        segments=(_segment(0, 8), _segment(12, 16)),
    )

    assert table.visible_token_count == 12
    assert table.epoch == 2


@pytest.mark.parametrize(
    ("segments", "message"),
    [
        ((_segment(4, 4),), "non-empty"),
        ((_segment(8, 12), _segment(4, 8)), "ordered"),
        ((_segment(0, 20),), "exceeds"),
        ((_segment(0, 8, physical_tokens=7),), "visible_token_count"),
    ],
)
def test_virtual_block_table_rejects_invalid_layouts(
    segments: tuple[KVVisibleSegment, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        VirtualBlockTable(
            request_id="req",
            epoch=0,
            logical_token_count=16,
            visible_token_count=8,
            segments=segments,
        )


def test_virtual_block_table_rejects_negative_epoch() -> None:
    with pytest.raises(ValueError, match="epoch"):
        VirtualBlockTable(
            request_id="req",
            epoch=-1,
            logical_token_count=0,
            visible_token_count=0,
            segments=(),
        )
