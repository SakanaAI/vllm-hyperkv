# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Core-owned virtual KV layout table.

Owns:
- Validation of committed visible KV segments in logical-token space.
- Epoch-tagged immutable snapshots used by policies and tests.

Does not own:
- Block allocation/freeing or producer execution.

Key contracts:
- Segments are ordered, non-overlapping, and non-empty.
- `visible_token_count` is physical/attention-visible length, not transcript length.
"""

from __future__ import annotations

from dataclasses import dataclass

from vllm.v1.kv_layout.interfaces import KVVisibleSegment


@dataclass(frozen=True, slots=True)
class VirtualBlockTable:
    request_id: str
    epoch: int
    logical_token_count: int
    visible_token_count: int
    segments: tuple[KVVisibleSegment, ...]

    def __post_init__(self) -> None:
        if self.epoch < 0:
            raise ValueError("VirtualBlockTable.epoch must be non-negative")
        if self.logical_token_count < 0:
            raise ValueError("logical_token_count must be non-negative")
        if self.visible_token_count < 0:
            raise ValueError("visible_token_count must be non-negative")
        previous_end = -1
        physical_tokens = 0
        for segment in self.segments:
            if segment.logical_span.length <= 0:
                raise ValueError("visible layout segments must be non-empty")
            if segment.logical_span.start < previous_end:
                raise ValueError("visible layout segments must be ordered")
            if segment.logical_span.start == previous_end:
                # Adjacent segments are allowed when their kind or producer differs.
                pass
            previous_end = segment.logical_span.end
            if segment.logical_span.end > self.logical_token_count:
                raise ValueError("visible segment exceeds logical_token_count")
            physical_tokens += segment.physical_token_count
        if physical_tokens != self.visible_token_count:
            raise ValueError(
                "visible_token_count must equal the sum of segment physical tokens"
            )

    @classmethod
    def empty(cls, request_id: str) -> VirtualBlockTable:
        return cls(
            request_id=request_id,
            epoch=0,
            logical_token_count=0,
            visible_token_count=0,
            segments=(),
        )

    def with_segments(
        self,
        *,
        epoch: int,
        logical_token_count: int,
        visible_token_count: int,
        segments: tuple[KVVisibleSegment, ...],
    ) -> VirtualBlockTable:
        return VirtualBlockTable(
            request_id=self.request_id,
            epoch=epoch,
            logical_token_count=logical_token_count,
            visible_token_count=visible_token_count,
            segments=segments,
        )
