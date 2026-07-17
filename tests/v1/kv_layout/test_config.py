# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for the experimental per-request dynamic KV config parser.

Key contracts:
- Missing `kv_memory` leaves dynamic KV disabled.
- Invalid knobs fail before scheduler/KV-cache state is mutated.
"""

import pytest

from vllm.v1.kv_layout.config import KVMemoryConfig


def test_missing_extra_args_disables_dynamic_kv() -> None:
    assert KVMemoryConfig.from_extra_args(None) is None
    assert KVMemoryConfig.from_extra_args({}) is None


def test_valid_config_is_typed() -> None:
    config = KVMemoryConfig.from_extra_args(
        {
            "kv_memory": {
                "policy": "prompt_sliding_tail",
                "policy_args": {"tail_tokens": 16},
                "policy_variant": "overlap_no_refresh",
                "commit_mode": "overlap",
                "pending_output_mode": "continue_until_commit",
                "preemption_mode": "fail",
                "preemption_error_code": "hyperkv_overlap_preempted",
                "max_inflight_jobs_per_request": 2,
                "max_compression_lag_tokens": 8,
                "backpressure_action": "stall",
                "fail_on_materialization_error": False,
            }
        }
    )

    assert config is not None
    assert config.enabled
    assert config.policy == "prompt_sliding_tail"
    assert config.policy_args == {"tail_tokens": 16}
    assert config.policy_variant == "overlap_no_refresh"
    assert config.commit_mode == "overlap"
    assert config.pending_output_mode == "continue_until_commit"
    assert config.preemption_mode == "fail"
    assert config.preemption_error_code == "hyperkv_overlap_preempted"
    assert config.max_inflight_jobs_per_request == 2
    assert config.max_compression_lag_tokens == 8
    assert not config.fail_on_materialization_error


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ([], "must be an object"),
        ({"unknown": True}, "unknown key"),
        ({"policy": ""}, "non-empty"),
        ({"policy_args": []}, "policy_args"),
        ({"commit_mode": "later"}, "commit_mode"),
        ({"policy_variant": "bad variant"}, "policy_variant"),
        (
            {
                "policy_variant": "overlap_no_refresh",
                "commit_mode": "overlap",
                "pending_output_mode": "continue_until_commit",
            },
            "max_compression_lag_tokens",
        ),
        (
            {
                "policy_variant": "overlap_no_refresh",
                "commit_mode": "barrier",
                "pending_output_mode": "continue_until_commit",
            },
            "barrier compatibility",
        ),
        ({"preemption_mode": "fail"}, "preemption_error_code"),
        ({"max_inflight_jobs_per_request": 0}, "positive integer"),
        ({"backpressure_action": "ignore"}, "backpressure_action"),
        ({"fail_on_materialization_error": "yes"}, "boolean"),
    ],
)
def test_invalid_config_fails_fast(raw: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        KVMemoryConfig.from_extra_args({"kv_memory": raw})
