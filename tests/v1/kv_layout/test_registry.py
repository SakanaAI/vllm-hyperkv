# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Registry tests for dynamic KV worker materializers.

Key contracts:
- Worker materializers are registered by generic names, not algorithm-specific
  scheduler branches.
- Duplicate registration is idempotent only for the same factory object.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from uuid import uuid4

import pytest

from vllm.v1.kv_layout.interfaces import (
    KVCacheGeometry,
    KVMaterializationContext,
    KVMaterializationJob,
)
from vllm.v1.kv_layout.policies import DynamicNoopCachePolicy
from vllm.v1.kv_layout.registry import KVLayoutRegistry


def test_dynamic_noop_policy_is_registered() -> None:
    assert "dynamic_noop" in KVLayoutRegistry.registered_policies()
    assert isinstance(
        KVLayoutRegistry.get_policy("dynamic_noop", {}), DynamicNoopCachePolicy
    )


class _NoopWorkerMaterializer:
    name = "noop-test-materializer"

    def supports(self, job: KVMaterializationJob, geometry: KVCacheGeometry) -> bool:
        del job, geometry
        return True

    def materialize(
        self, context: KVMaterializationContext
    ) -> Mapping[str, object] | None:
        del context
        return {}

    def cancel(self, job_ids: Collection[str]) -> None:
        del job_ids

    def cleanup_request(self, request_id: str) -> None:
        del request_id


def test_worker_materializer_registration_and_lookup() -> None:
    name = f"worker_materializer_{uuid4().hex}"

    def factory() -> _NoopWorkerMaterializer:
        materializer = _NoopWorkerMaterializer()
        materializer.name = name
        return materializer

    KVLayoutRegistry.register_worker_materializer(name, factory)
    KVLayoutRegistry.register_worker_materializer(name, factory)

    assert KVLayoutRegistry.has_worker_materializer(name)
    assert name in KVLayoutRegistry.registered_worker_materializers()
    assert KVLayoutRegistry.get_worker_materializer(name).name == name


def test_worker_materializer_duplicate_different_factory_fails() -> None:
    name = f"worker_materializer_{uuid4().hex}"

    def factory_a() -> _NoopWorkerMaterializer:
        return _NoopWorkerMaterializer()

    def factory_b() -> _NoopWorkerMaterializer:
        return _NoopWorkerMaterializer()

    KVLayoutRegistry.register_worker_materializer(name, factory_a)

    with pytest.raises(ValueError, match="worker materializer"):
        KVLayoutRegistry.register_worker_materializer(name, factory_b)


def test_unknown_worker_materializer_fails_with_registered_names() -> None:
    with pytest.raises(ValueError, match="Unknown KV worker materializer"):
        KVLayoutRegistry.get_worker_materializer(f"missing_{uuid4().hex}")
