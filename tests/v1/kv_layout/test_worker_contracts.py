# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Worker-side contracts for committed dynamic KV layouts.

Key contracts:
- Layout commits replace physical block rows without treating the request as a
  preemption resume.
- Logical model positions remain append-only while KV slot positions use the
  compact visible-cache cursor.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm.v1.worker.gpu_model_runner as gpu_model_runner_module
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.kv_layout.config import KV_MEMORY_EXTRA_ARG_KEY
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


class _FakeBlockTable:
    def __init__(self) -> None:
        self.added_rows: list[tuple[tuple[list[int], ...], int]] = []
        self.appended_rows: list[tuple[tuple[list[int], ...], int]] = []

    def add_row(self, block_ids: tuple[list[int], ...], req_index: int) -> None:
        self.added_rows.append((block_ids, req_index))

    def append_row(self, block_ids: tuple[list[int], ...], req_index: int) -> None:
        self.appended_rows.append((block_ids, req_index))


class _FakeInputBatch:
    def __init__(self, req_id: str) -> None:
        self.req_id_to_index = {req_id: 0}
        self.prev_req_id_to_index: dict[str, int] = {}
        self.num_computed_tokens_cpu = np.zeros(1, dtype=np.int64)
        self.kv_visible_tokens_cpu = np.zeros(1, dtype=np.int64)
        self.kv_layout_epoch_cpu = np.zeros(1, dtype=np.int64)
        self.num_prompt_tokens = np.array([4], dtype=np.int64)
        self.num_tokens_no_spec = np.array([12], dtype=np.int64)
        self.block_table = _FakeBlockTable()
        self.updated_specs: list[str] = []
        self.condensed = False
        self.refreshed = False

    def remove_request(self, req_id: str) -> None:
        self.req_id_to_index.pop(req_id, None)

    def add_request(self, request: CachedRequestState) -> None:
        self.req_id_to_index[request.req_id] = 0

    def update_req_spec_token_ids(
        self,
        request: CachedRequestState,
        scheduled_spec_tokens: dict[str, list[int]],
    ) -> None:
        del scheduled_spec_tokens
        self.updated_specs.append(request.req_id)

    def condense(self) -> None:
        self.condensed = True

    def refresh_metadata(self) -> None:
        self.refreshed = True


def _cached_state(req_id: str) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3, 4],
        mm_features=[],
        sampling_params=SamplingParams(),
        generator=None,
        block_ids=([10, 11, 12],),
        num_computed_tokens=12,
        output_token_ids=[5] * 8,
        kv_visible_tokens=12,
        kv_layout_epoch=0,
    )


def _scheduler_output(req_id: str) -> SchedulerOutput:
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=[req_id],
            resumed_req_ids=set(),
            layout_replaced_req_ids={req_id},
            new_token_ids=[[]],
            all_token_ids={req_id: [1, 2, 3, 4, *([5] * 12)]},
            new_block_ids=[([20, 21],)],
            num_computed_tokens=[16],
            num_output_tokens=[12],
            kv_visible_tokens=[8],
            kv_layout_epochs=[2],
        ),
        num_scheduled_tokens={req_id: 1},
        total_num_scheduled_tokens=1,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def test_layout_commit_replaces_resident_worker_block_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req_id = "req"
    runner = SimpleNamespace(
        requests={req_id: _cached_state(req_id)},
        num_prompt_logprobs={},
        late_interaction_runner=Mock(),
        input_batch=_FakeInputBatch(req_id),
        encoder_cache={},
        speculative_config=None,
        use_async_spec_decode=False,
        use_async_scheduling=False,
        uses_mrope=False,
        uses_xdrope_dim=0,
        is_pooling_model=False,
        _may_reorder_batch=Mock(),
    )
    monkeypatch.setattr(
        gpu_model_runner_module,
        "get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    result = GPUModelRunner._update_states(runner, _scheduler_output(req_id))

    request = runner.requests[req_id]
    input_batch = runner.input_batch
    assert result is None
    assert request.block_ids == ([20, 21],)
    assert request.num_computed_tokens == 16
    assert request.kv_visible_tokens == 8
    assert request.kv_layout_epoch == 2
    assert input_batch.num_computed_tokens_cpu[0] == 16
    assert input_batch.kv_visible_tokens_cpu[0] == 8
    assert input_batch.kv_layout_epoch_cpu[0] == 2
    assert input_batch.block_table.added_rows == [(([20, 21],), 0)]
    assert input_batch.block_table.appended_rows == []
    assert input_batch.condensed
    assert input_batch.refreshed


def test_dynamic_kv_positions_keep_logical_and_physical_cursors_separate() -> None:
    num_computed_tokens = torch.tensor([17, 32], dtype=torch.int64)
    kv_visible_tokens = torch.tensor([13, 28], dtype=torch.int64)
    req_indices = torch.tensor([0, 0, 1], dtype=torch.int64)
    query_positions = torch.tensor([0, 1, 0], dtype=torch.int64)
    num_scheduled_tokens = torch.tensor([2, 1], dtype=torch.int64)

    positions, kv_slot_positions, seq_lens = (
        GPUModelRunner._compute_logical_and_kv_positions(
            num_computed_tokens=num_computed_tokens,
            kv_visible_tokens=kv_visible_tokens,
            req_indices=req_indices,
            query_positions=query_positions,
            num_scheduled_tokens=num_scheduled_tokens,
        )
    )

    assert positions.tolist() == [17, 18, 32]
    assert kv_slot_positions.tolist() == [13, 14, 28]
    assert seq_lens.tolist() == [15, 29]


def test_dynamic_kv_requests_force_async_output_token_tracking() -> None:
    input_batch = InputBatch(
        max_num_reqs=2,
        max_model_len=16,
        max_num_batched_tokens=16,
        device=torch.device("cpu"),
        pin_memory=False,
        vocab_size=1024,
        block_sizes=[16],
        kernel_block_sizes=[16],
    )
    request = CachedRequestState(
        req_id="req",
        prompt_token_ids=[1, 2],
        mm_features=[],
        sampling_params=SamplingParams(
            extra_args={KV_MEMORY_EXTRA_ARG_KEY: {"policy": "test_dynamic_kv"}}
        ),
        generator=None,
        block_ids=([1],),
        num_computed_tokens=2,
        output_token_ids=[-1],
    )

    input_batch.add_request(request)
    input_batch.refresh_metadata()

    assert input_batch.dynamic_kv_req_ids == {"req"}
    assert input_batch.sampling_metadata.output_token_ids == [request.output_token_ids]

    input_batch.remove_request("req")
    input_batch.condense()
    input_batch.refresh_metadata()

    assert not input_batch.dynamic_kv_req_ids
    assert input_batch.sampling_metadata.output_token_ids == []


def test_non_dynamic_visible_cursor_follows_async_spec_correction() -> None:
    corrected_num_computed_tokens = torch.tensor([7, 30], dtype=torch.int64)
    optimistic_num_computed_tokens_cpu = torch.tensor([9, 30], dtype=torch.int32)
    kv_visible_tokens_cpu = torch.tensor([9, 24], dtype=torch.int32)

    kv_visible_tokens = GPUModelRunner._resolve_kv_visible_tokens(
        num_computed_tokens=corrected_num_computed_tokens,
        num_computed_tokens_cpu=optimistic_num_computed_tokens_cpu,
        kv_visible_tokens_cpu=kv_visible_tokens_cpu,
    )

    assert kv_visible_tokens.tolist() == [7, 24]
