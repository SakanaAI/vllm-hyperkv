# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Experimental request-level configuration for dynamic KV layout.

Owns:
- Parsing the internal `kv_memory` request extra-arg into a typed contract.
- Validating generic policy/materialization knobs before scheduler admission.

Does not own:
- Feature-combination validation that depends on scheduler/model config.
- Policy-specific argument validation beyond requiring a mapping.

Key contracts:
- Absence of `kv_memory` means dynamic KV layout is disabled.
- There is one canonical request extra-arg key: `kv_memory`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

KV_MEMORY_EXTRA_ARG_KEY = "kv_memory"
KVCommitMode = Literal["immediate", "barrier", "overlap"]
KVBackpressureAction = Literal["stall", "fail"]

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "policy",
        "policy_args",
        "commit_mode",
        "max_inflight_jobs_per_request",
        "max_inflight_jobs_total",
        "max_reserved_target_blocks",
        "max_uncommitted_source_tokens_per_request",
        "max_compression_lag_tokens",
        "backpressure_action",
        "fail_on_materialization_error",
    }
)
_ALLOWED_COMMIT_MODES = frozenset({"immediate", "barrier", "overlap"})
_ALLOWED_BACKPRESSURE_ACTIONS = frozenset({"stall", "fail"})


@dataclass(frozen=True, slots=True)
class KVMemoryConfig:
    """Typed experimental dynamic KV layout request config."""

    policy: str = "none"
    policy_args: Mapping[str, object] = field(default_factory=dict)
    commit_mode: KVCommitMode = "immediate"
    max_inflight_jobs_per_request: int = 1
    max_inflight_jobs_total: int | None = None
    max_reserved_target_blocks: int | None = None
    max_uncommitted_source_tokens_per_request: int | None = None
    max_compression_lag_tokens: int | None = None
    backpressure_action: KVBackpressureAction = "stall"
    fail_on_materialization_error: bool = True

    @property
    def enabled(self) -> bool:
        return self.policy != "none"

    @classmethod
    def from_extra_args(
        cls, extra_args: Mapping[str, object] | None
    ) -> KVMemoryConfig | None:
        if extra_args is None or KV_MEMORY_EXTRA_ARG_KEY not in extra_args:
            return None
        raw_config = extra_args[KV_MEMORY_EXTRA_ARG_KEY]
        return cls.from_object(raw_config)

    @classmethod
    def from_object(cls, raw_config: object) -> KVMemoryConfig:
        if not isinstance(raw_config, Mapping):
            raise ValueError(
                f"`{KV_MEMORY_EXTRA_ARG_KEY}` must be an object, got "
                f"{type(raw_config).__name__}"
            )

        unknown = set(raw_config) - _ALLOWED_CONFIG_KEYS
        if unknown:
            unknown_str = ", ".join(sorted(str(key) for key in unknown))
            raise ValueError(
                f"`{KV_MEMORY_EXTRA_ARG_KEY}` contains unknown key(s): "
                f"{unknown_str}"
            )

        policy = _as_str(raw_config.get("policy", "none"), "policy")
        if not policy:
            raise ValueError("`kv_memory.policy` must be a non-empty string")

        policy_args = raw_config.get("policy_args", {})
        if not isinstance(policy_args, Mapping):
            raise ValueError("`kv_memory.policy_args` must be an object")

        commit_mode = _as_literal(
            raw_config.get("commit_mode", "immediate"),
            "commit_mode",
            _ALLOWED_COMMIT_MODES,
        )
        backpressure_action = _as_literal(
            raw_config.get("backpressure_action", "stall"),
            "backpressure_action",
            _ALLOWED_BACKPRESSURE_ACTIONS,
        )

        return cls(
            policy=policy,
            policy_args=dict(policy_args),
            commit_mode=commit_mode,  # type: ignore[arg-type]
            max_inflight_jobs_per_request=_as_positive_int(
                raw_config.get("max_inflight_jobs_per_request", 1),
                "max_inflight_jobs_per_request",
            ),
            max_inflight_jobs_total=_as_optional_positive_int(
                raw_config.get("max_inflight_jobs_total"),
                "max_inflight_jobs_total",
            ),
            max_reserved_target_blocks=_as_optional_positive_int(
                raw_config.get("max_reserved_target_blocks"),
                "max_reserved_target_blocks",
            ),
            max_uncommitted_source_tokens_per_request=_as_optional_positive_int(
                raw_config.get("max_uncommitted_source_tokens_per_request"),
                "max_uncommitted_source_tokens_per_request",
            ),
            max_compression_lag_tokens=_as_optional_positive_int(
                raw_config.get("max_compression_lag_tokens"),
                "max_compression_lag_tokens",
            ),
            backpressure_action=backpressure_action,  # type: ignore[arg-type]
            fail_on_materialization_error=_as_bool(
                raw_config.get("fail_on_materialization_error", True),
                "fail_on_materialization_error",
            ),
        )


def _as_str(value: object, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"`kv_memory.{key}` must be a string")
    return value


def _as_literal(value: object, key: str, allowed: frozenset[str]) -> str:
    value_str = _as_str(value, key)
    if value_str not in allowed:
        allowed_str = ", ".join(sorted(allowed))
        raise ValueError(
            f"`kv_memory.{key}` must be one of: {allowed_str}; "
            f"got {value_str!r}"
        )
    return value_str


def _as_bool(value: object, key: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"`kv_memory.{key}` must be a boolean")
    return value


def _as_positive_int(value: object, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"`kv_memory.{key}` must be a positive integer")
    return value


def _as_optional_positive_int(value: object, key: str) -> int | None:
    if value is None:
        return None
    return _as_positive_int(value, key)
