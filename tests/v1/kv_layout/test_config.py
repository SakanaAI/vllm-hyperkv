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
                "commit_mode": "immediate",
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
        ({"max_inflight_jobs_per_request": 0}, "positive integer"),
        ({"backpressure_action": "ignore"}, "backpressure_action"),
        ({"fail_on_materialization_error": "yes"}, "boolean"),
    ],
)
def test_invalid_config_fails_fast(raw: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        KVMemoryConfig.from_extra_args({"kv_memory": raw})
