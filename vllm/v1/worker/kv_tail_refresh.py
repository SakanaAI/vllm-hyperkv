# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validation helpers for dynamic-KV tail refresh slot authorization.

The model runner may replay tail tokens only into the slots reserved by the
scheduler-proposed post-materialization block row. Keep this check separate
from GPUModelRunner so unit tests can cover the authorization boundary without
constructing a full runner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from vllm.v1.kv_layout.interfaces import KVMaterializationJob


def validate_tail_refresh_slot_mapping(
    job: KVMaterializationJob,
    slot_mappings_by_group: Mapping[int, torch.Tensor],
    *,
    block_sizes_by_group: Sequence[int],
) -> None:
    """Reject slot mappings that write outside the planned raw-tail span."""

    plan = job.tail_refresh_plan
    if plan is None:
        return
    if len(block_sizes_by_group) != len(plan.block_ids_by_group):
        raise ValueError(
            "KV tail refresh block-size group count mismatch: "
            f"block_sizes={len(block_sizes_by_group)}, "
            f"plan_groups={len(plan.block_ids_by_group)}"
        )
    token_count = int(plan.token_count)
    for group_id, block_ids in enumerate(plan.block_ids_by_group):
        slot_mapping = slot_mappings_by_group.get(group_id)
        if slot_mapping is None:
            raise ValueError(
                f"KV tail refresh missing slot mapping for group {group_id}"
            )
        block_size = int(block_sizes_by_group[group_id])
        if block_size <= 0:
            raise ValueError(
                f"KV tail refresh block size must be positive: {block_size}"
            )
        end_block_index = (int(plan.kv_slot_span.end) + block_size - 1) // block_size
        if end_block_index > len(block_ids):
            raise ValueError(
                "KV tail refresh authorized span exceeds proposed block row: "
                f"group={group_id}, end_block_index={end_block_index}, "
                f"row_blocks={len(block_ids)}"
            )
        device = slot_mapping.device
        positions = torch.arange(
            int(plan.kv_slot_span.start),
            int(plan.kv_slot_span.end),
            dtype=torch.long,
            device=device,
        )
        block_ids_tensor = torch.tensor(block_ids, dtype=torch.long, device=device)
        expected_slots = (
            block_ids_tensor[positions // block_size] * block_size
            + (positions % block_size)
        )
        actual_slots = slot_mapping[:token_count].to(dtype=torch.long, device=device)
        if not torch.equal(actual_slots, expected_slots):
            raise ValueError(
                "KV tail refresh slot mapping escaped authorized tail span: "
                f"group={group_id}, expected={expected_slots.cpu().tolist()}, "
                f"actual={actual_slots.cpu().tolist()}"
            )


__all__ = ["validate_tail_refresh_slot_mapping"]
