# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental dynamic KV layout contracts and registries."""

from vllm.v1.kv_layout.config import KVMemoryConfig
from vllm.v1.kv_layout.interfaces import (
    KVMaterializationIntent,
    KVMaterializationJob,
    KVMaterializationResult,
    KVRetentionPlan,
    KVVisibleSegment,
    LogicalTokenSpan,
    PhysicalKVSpan,
)
from vllm.v1.kv_layout.layout import VirtualBlockTable
from vllm.v1.kv_layout.registry import KVLayoutRegistry

__all__ = [
    "KVLayoutRegistry",
    "KVMaterializationIntent",
    "KVMaterializationJob",
    "KVMaterializationResult",
    "KVMemoryConfig",
    "KVRetentionPlan",
    "KVVisibleSegment",
    "LogicalTokenSpan",
    "PhysicalKVSpan",
    "VirtualBlockTable",
]
