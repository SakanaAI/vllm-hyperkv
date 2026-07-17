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

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

KV_MEMORY_EXTRA_ARG_KEY = "kv_memory"
KVCommitMode = Literal["immediate", "barrier", "overlap"]
KVBackpressureAction = Literal["stall", "fail"]
KVPendingOutputMode = Literal[
    "passthrough", "retain", "resample_after_refresh", "continue_until_commit"
]
KVPreemptionMode = Literal["recompute", "fail"]

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "policy",
        "policy_args",
        "policy_variant",
        "commit_mode",
        "pending_output_mode",
        "preemption_mode",
        "preemption_error_code",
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
_ALLOWED_PENDING_OUTPUT_MODES = frozenset(
    {"passthrough", "retain", "resample_after_refresh", "continue_until_commit"}
)
_ALLOWED_PREEMPTION_MODES = frozenset({"recompute", "fail"})
_POLICY_VARIANT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_PREEMPTION_ERROR_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,127}")


@dataclass(frozen=True, slots=True)
class KVMemoryConfig:
    """Typed experimental dynamic KV layout request config."""

    policy: str = "none"
    policy_args: Mapping[str, object] = field(default_factory=dict)
    policy_variant: str = "default"
    commit_mode: KVCommitMode = "immediate"
    pending_output_mode: KVPendingOutputMode = "passthrough"
    preemption_mode: KVPreemptionMode = "recompute"
    preemption_error_code: str | None = None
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
                f"`{KV_MEMORY_EXTRA_ARG_KEY}` contains unknown key(s): {unknown_str}"
            )

        policy = _as_str(raw_config.get("policy", "none"), "policy")
        if not policy:
            raise ValueError("`kv_memory.policy` must be a non-empty string")

        policy_args = raw_config.get("policy_args", {})
        if not isinstance(policy_args, Mapping):
            raise ValueError("`kv_memory.policy_args` must be an object")

        policy_variant = _as_policy_variant(raw_config.get("policy_variant", "default"))
        commit_mode = _as_literal(
            raw_config.get("commit_mode", "immediate"),
            "commit_mode",
            _ALLOWED_COMMIT_MODES,
        )
        pending_output_mode = _as_literal(
            raw_config.get("pending_output_mode", "passthrough"),
            "pending_output_mode",
            _ALLOWED_PENDING_OUTPUT_MODES,
        )
        preemption_mode = _as_literal(
            raw_config.get("preemption_mode", "recompute"),
            "preemption_mode",
            _ALLOWED_PREEMPTION_MODES,
        )
        preemption_error_code = _as_optional_str(
            raw_config.get("preemption_error_code"), "preemption_error_code"
        )
        _validate_preemption(
            mode=preemption_mode,
            error_code=preemption_error_code,
        )
        max_compression_lag_tokens = _as_optional_positive_int(
            raw_config.get("max_compression_lag_tokens"),
            "max_compression_lag_tokens",
        )
        _validate_policy_provenance(
            policy_variant=policy_variant,
            commit_mode=commit_mode,
            pending_output_mode=pending_output_mode,
            max_compression_lag_tokens=max_compression_lag_tokens,
        )
        backpressure_action = _as_literal(
            raw_config.get("backpressure_action", "stall"),
            "backpressure_action",
            _ALLOWED_BACKPRESSURE_ACTIONS,
        )

        return cls(
            policy=policy,
            policy_args=dict(policy_args),
            policy_variant=policy_variant,
            commit_mode=commit_mode,  # type: ignore[arg-type]
            pending_output_mode=pending_output_mode,  # type: ignore[arg-type]
            preemption_mode=preemption_mode,  # type: ignore[arg-type]
            preemption_error_code=preemption_error_code,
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
            max_compression_lag_tokens=max_compression_lag_tokens,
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
            f"`kv_memory.{key}` must be one of: {allowed_str}; got {value_str!r}"
        )
    return value_str


def _as_optional_str(value: object, key: str) -> str | None:
    if value is None:
        return None
    return _as_str(value, key)


def _as_policy_variant(value: object) -> str:
    value_str = _as_str(value, "policy_variant")
    if _POLICY_VARIANT_PATTERN.fullmatch(value_str) is None:
        raise ValueError(
            "`kv_memory.policy_variant` must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
        )
    return value_str


def _validate_preemption(*, mode: str, error_code: str | None) -> None:
    if mode == "fail":
        if error_code is None:
            raise ValueError(
                "`kv_memory.preemption_error_code` is required when "
                "preemption_mode='fail'"
            )
        if _PREEMPTION_ERROR_PATTERN.fullmatch(error_code) is None:
            raise ValueError(
                "`kv_memory.preemption_error_code` must match [a-z][a-z0-9_]{0,127}"
            )
    elif error_code is not None:
        raise ValueError(
            "`kv_memory.preemption_error_code` is forbidden when "
            "preemption_mode='recompute'"
        )


def _validate_policy_provenance(
    *,
    policy_variant: str,
    commit_mode: str,
    pending_output_mode: str,
    max_compression_lag_tokens: int | None,
) -> None:
    provenance_enabled = (
        policy_variant != "default" or pending_output_mode != "passthrough"
    )
    if not provenance_enabled:
        return
    if policy_variant == "default" or pending_output_mode == "passthrough":
        raise ValueError(
            "non-default policy_variant and non-passthrough pending_output_mode "
            "must be configured together"
        )
    if commit_mode == "immediate":
        raise ValueError("non-default policy_variant does not support immediate commit")
    if commit_mode == "barrier":
        if max_compression_lag_tokens is not None:
            raise ValueError(
                "barrier policy provenance forbids max_compression_lag_tokens"
            )
        if pending_output_mode not in {"retain", "resample_after_refresh"}:
            raise ValueError(
                "policy provenance violates the barrier compatibility matrix"
            )
        return
    if pending_output_mode != "continue_until_commit":
        raise ValueError("policy provenance violates the overlap compatibility matrix")
    if max_compression_lag_tokens is None:
        raise ValueError(
            "overlap policy provenance requires max_compression_lag_tokens"
        )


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
