# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Target-block writer tests for dynamic KV materialization.

Key contracts:
- Materializers can write only through reserved physical target blocks.
- Shape/dtype/device mismatches fail before corrupting KV cache tensors.
- Unused slots in the final partial block are zeroed deterministically.
"""

from __future__ import annotations

import pytest
import torch

from vllm.v1.kv_layout.interfaces import PhysicalKVSpan
from vllm.v1.worker.kv_block_writer import KVCacheBlockWriter


def test_writer_writes_kv_first_layout_and_zeros_partial_block() -> None:
    cache = torch.full((2, 4, 4, 2, 3), -1.0, dtype=torch.float32)
    writer = KVCacheBlockWriter(
        kv_caches=[cache],
        target_spans=(PhysicalKVSpan(0, (1, 2), token_count=6),),
        block_size=4,
    )
    keys = torch.arange(1 * 2 * 6 * 3, dtype=torch.float32).reshape(1, 2, 6, 3)
    values = keys + 1000

    writer.write_kv(keys, values)

    expected_keys = keys[0].permute(1, 0, 2)
    expected_values = values[0].permute(1, 0, 2)
    torch.testing.assert_close(cache[0, 1], expected_keys[:4])
    torch.testing.assert_close(cache[1, 1], expected_values[:4])
    torch.testing.assert_close(cache[0, 2, :2], expected_keys[4:])
    torch.testing.assert_close(cache[1, 2, :2], expected_values[4:])
    assert torch.count_nonzero(cache[0, 2, 2:]) == 0
    assert torch.count_nonzero(cache[1, 2, 2:]) == 0
    assert writer.wrote


def test_writer_writes_block_first_layout() -> None:
    cache = torch.full((4, 2, 4, 2, 3), -1.0, dtype=torch.float32)
    writer = KVCacheBlockWriter(
        kv_caches=[cache],
        target_spans=(PhysicalKVSpan(0, (0,), token_count=4),),
        block_size=4,
    )
    keys = torch.ones((1, 2, 4, 3), dtype=torch.float32)
    values = torch.full((1, 2, 4, 3), 2.0, dtype=torch.float32)

    writer.write_kv(keys, values)

    torch.testing.assert_close(cache[0, 0], torch.ones((4, 2, 3)))
    torch.testing.assert_close(cache[0, 1], torch.full((4, 2, 3), 2.0))


def test_writer_rejects_bad_dtype_without_writing() -> None:
    cache = torch.zeros((2, 2, 4, 2, 3), dtype=torch.float32)
    writer = KVCacheBlockWriter(
        kv_caches=[cache],
        target_spans=(PhysicalKVSpan(0, (0,), token_count=4),),
        block_size=4,
    )
    keys = torch.ones((1, 2, 4, 3), dtype=torch.float16)
    values = torch.ones((1, 2, 4, 3), dtype=torch.float32)

    with pytest.raises(ValueError, match="dtype mismatch"):
        writer.write_kv(keys, values)

    assert not writer.wrote
    assert torch.count_nonzero(cache) == 0


def test_writer_rejects_multiple_cache_groups_for_initial_implementation() -> None:
    cache = torch.zeros((2, 2, 4, 2, 3), dtype=torch.float32)

    with pytest.raises(ValueError, match="exactly one KV cache group"):
        KVCacheBlockWriter(
            kv_caches=[cache],
            target_spans=(
                PhysicalKVSpan(0, (0,), token_count=4),
                PhysicalKVSpan(1, (0,), token_count=4),
            ),
            block_size=4,
        )
