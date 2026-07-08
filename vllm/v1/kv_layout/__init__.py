# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental dynamic KV layout contracts and registries."""

from vllm.v1.kv_layout.config import KVMemoryConfig
from vllm.v1.kv_layout.interfaces import (
    KVCacheGeometry,
    KVMaterializationCommand,
    KVMaterializationContext,
    KVMaterializationIntent,
    KVMaterializationJob,
    KVMaterializationResult,
    KVMaterializationResultRecorder,
    KVRetentionPlan,
    KVRuntimeMemorySnapshot,
    KVTailRefreshMode,
    KVTailRefreshPlan,
    KVTailRefreshRunner,
    KVTargetBlockWriter,
    KVVisibleSegment,
    KVWorkerMaterializer,
    LogicalTokenSpan,
    PhysicalKVSpan,
)
from vllm.v1.kv_layout.layout import VirtualBlockTable
from vllm.v1.kv_layout.registry import KVLayoutRegistry

__all__ = [
    "KVCacheGeometry",
    "KVLayoutRegistry",
    "KVMaterializationCommand",
    "KVMaterializationContext",
    "KVMaterializationIntent",
    "KVMaterializationJob",
    "KVMaterializationResult",
    "KVMaterializationResultRecorder",
    "KVMemoryConfig",
    "KVRetentionPlan",
    "KVRuntimeMemorySnapshot",
    "KVTailRefreshMode",
    "KVTailRefreshPlan",
    "KVTailRefreshRunner",
    "KVTargetBlockWriter",
    "KVWorkerMaterializer",
    "KVVisibleSegment",
    "LogicalTokenSpan",
    "PhysicalKVSpan",
    "VirtualBlockTable",
]
