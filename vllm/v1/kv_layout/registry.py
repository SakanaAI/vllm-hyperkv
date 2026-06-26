# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Registry for dynamic KV policies and materialization producers.

Owns:
- Re-entrant registration of policy and producer factories.
- Fail-fast lookup for unknown names.

Does not own:
- Plugin discovery. vLLM's existing plugin loader calls registration functions.
- Policy/protocol implementation details.

Key contracts:
- Duplicate registration of the same object is idempotent.
- Duplicate registration of a different object under the same name fails.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from vllm.v1.kv_layout.interfaces import KVSegmentProducer
from vllm.v1.kv_layout.policies import (
    CachePolicy,
    NoopCachePolicy,
    PeriodicRawTruncationPolicy,
    PromptSlidingTailPolicy,
)

PolicyFactory = Callable[[Mapping[str, object] | None], CachePolicy]
ProducerFactory = Callable[[], KVSegmentProducer]


class KVLayoutRegistry:
    _policy_factories: dict[str, PolicyFactory] = {}
    _producer_factories: dict[str, ProducerFactory] = {}

    @classmethod
    def register_policy(cls, name: str, factory: PolicyFactory) -> None:
        _validate_name(name, "policy")
        existing = cls._policy_factories.get(name)
        if existing is factory:
            return
        if existing is not None:
            raise ValueError(f"KV layout policy {name!r} is already registered")
        cls._policy_factories[name] = factory

    @classmethod
    def get_policy(
        cls, name: str, policy_args: Mapping[str, object] | None
    ) -> CachePolicy:
        try:
            factory = cls._policy_factories[name]
        except KeyError as exc:
            known = ", ".join(sorted(cls._policy_factories)) or "<none>"
            raise ValueError(
                f"Unknown KV layout policy {name!r}. Registered policies: {known}"
            ) from exc
        return factory(policy_args)

    @classmethod
    def register_producer(cls, name: str, factory: ProducerFactory) -> None:
        _validate_name(name, "producer")
        existing = cls._producer_factories.get(name)
        if existing is factory:
            return
        if existing is not None:
            raise ValueError(f"KV materialization producer {name!r} is registered")
        cls._producer_factories[name] = factory

    @classmethod
    def get_producer(cls, name: str) -> KVSegmentProducer:
        try:
            factory = cls._producer_factories[name]
        except KeyError as exc:
            known = ", ".join(sorted(cls._producer_factories)) or "<none>"
            raise ValueError(
                f"Unknown KV materialization producer {name!r}. "
                f"Registered producers: {known}"
            ) from exc
        return factory()

    @classmethod
    def registered_policies(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._policy_factories))

    @classmethod
    def registered_producers(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._producer_factories))


def register_builtin_kv_layout_components() -> None:
    KVLayoutRegistry.register_policy("none", NoopCachePolicy)
    KVLayoutRegistry.register_policy("prompt_sliding_tail", PromptSlidingTailPolicy)
    KVLayoutRegistry.register_policy(
        "periodic_raw_truncation", PeriodicRawTruncationPolicy
    )


def _validate_name(name: str, kind: str) -> None:
    if not name:
        raise ValueError(f"KV layout {kind} name must be non-empty")


register_builtin_kv_layout_components()
