# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Safe target-block writer for dynamic KV materialization.

Owns:
- Validation and writes into scheduler-reserved physical KV blocks.
- Deterministic zeroing of unused slots in a final partial target block.

Does not own:
- KV block allocation/freeing or block-table rewrites.
- Materialization algorithm implementations.

Key contracts:
- Only reserved target block IDs are writable through this facade.
- The first implementation supports unquantized 5D full-attention cache layouts
  `(2, blocks, block, heads, dim)` and `(blocks, 2, block, heads, dim)`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

import torch

from vllm.v1.kv_layout.interfaces import (
    KVCacheGeometry,
    KVTargetBlockWriter,
    PhysicalKVSpan,
)


class KVCacheBlockWriter(KVTargetBlockWriter):
    def __init__(
        self,
        *,
        kv_caches: Sequence[torch.Tensor],
        target_spans: tuple[PhysicalKVSpan, ...],
        block_size: int,
    ) -> None:
        if not kv_caches:
            raise ValueError("KV target writer requires at least one KV cache tensor")
        if len(target_spans) != 1:
            raise ValueError(
                "KV target writer currently supports exactly one KV cache group; "
                f"got {len(target_spans)}"
            )
        self._kv_caches = tuple(kv_caches)
        self._target_spans = target_spans
        self._target_token_count = target_spans[0].token_count
        self._block_size = int(block_size)
        self._cancelled = False
        self._write_time_ms = 0.0
        self._wrote = False
        self._lock = threading.Lock()
        self._geometry = self._infer_geometry()

    @property
    def geometry(self) -> KVCacheGeometry:
        return self._geometry

    @property
    def target_spans(self) -> tuple[PhysicalKVSpan, ...]:
        return self._target_spans

    @property
    def target_token_count(self) -> int:
        return self._target_token_count

    @property
    def write_time_ms(self) -> float:
        return self._write_time_ms

    @property
    def wrote(self) -> bool:
        return self._wrote

    def cancel(self) -> None:
        self._cancelled = True
        # If a write is in progress, wait for it to finish before scheduler-owned
        # target blocks may be recycled. This is rare and preferable to a stale
        # background write racing with a new request using the same block.
        with self._lock:
            pass

    def write_layer_tensors(
        self,
        keys: Sequence[torch.Tensor],
        values: Sequence[torch.Tensor],
        *,
        layer_indices: Sequence[int] | None = None,
    ) -> None:
        if len(keys) != len(values):
            raise ValueError("keys and values must contain the same number of layers")
        if not keys:
            raise ValueError("keys/values must contain at least one layer")
        normalized_keys = [_normalize_layer_tensor(tensor, "key") for tensor in keys]
        normalized_values = [
            _normalize_layer_tensor(tensor, "value") for tensor in values
        ]
        stacked_keys = torch.stack(normalized_keys, dim=0)
        stacked_values = torch.stack(normalized_values, dim=0)
        self.write_kv(stacked_keys, stacked_values, layer_indices=layer_indices)

    def write_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        layer_indices: Sequence[int] | None = None,
    ) -> None:
        start_s = time.monotonic()
        with self._lock:
            self._check_not_cancelled()
            keys = _normalize_stacked_tensor(keys, "keys")
            values = _normalize_stacked_tensor(values, "values")
            if keys.shape != values.shape:
                raise ValueError(
                    "keys and values must have identical shape, got "
                    f"{tuple(keys.shape)} vs {tuple(values.shape)}"
                )
            num_layers, num_heads, num_tokens, head_dim = keys.shape
            if int(num_tokens) != self._target_token_count:
                raise ValueError(
                    "KV materializer output token count mismatch: expected "
                    f"{self._target_token_count}, got {int(num_tokens)}"
                )
            if int(num_heads) != self._geometry.num_kv_heads:
                raise ValueError(
                    "KV materializer head count mismatch: expected "
                    f"{self._geometry.num_kv_heads}, got {int(num_heads)}"
                )
            if int(head_dim) != self._geometry.head_size:
                raise ValueError(
                    "KV materializer head dimension mismatch: expected "
                    f"{self._geometry.head_size}, got {int(head_dim)}"
                )
            if str(keys.dtype) != self._geometry.dtype:
                raise ValueError(
                    "KV materializer key dtype mismatch: expected "
                    f"{self._geometry.dtype}, got {keys.dtype}"
                )
            if str(values.dtype) != self._geometry.dtype:
                raise ValueError(
                    "KV materializer value dtype mismatch: expected "
                    f"{self._geometry.dtype}, got {values.dtype}"
                )
            if str(keys.device) != self._geometry.device:
                raise ValueError(
                    "KV materializer key device mismatch: expected "
                    f"{self._geometry.device}, got {keys.device}"
                )
            if str(values.device) != self._geometry.device:
                raise ValueError(
                    "KV materializer value device mismatch: expected "
                    f"{self._geometry.device}, got {values.device}"
                )

            if layer_indices is None:
                layer_indices = tuple(range(num_layers))
            else:
                layer_indices = tuple(int(index) for index in layer_indices)
            if len(layer_indices) != int(num_layers):
                raise ValueError(
                    "layer_indices length must match materialized layer count: "
                    f"{len(layer_indices)} vs {int(num_layers)}"
                )

            for local_layer, layer_index in enumerate(layer_indices):
                if layer_index < 0 or layer_index >= len(self._kv_caches):
                    raise ValueError(
                        f"layer index {layer_index} is outside KV cache layer "
                        f"range [0, {len(self._kv_caches)})"
                    )
                cache = self._kv_caches[layer_index]
                self._validate_cache_tensor(cache, layer_index)
                self._write_one_layer(
                    cache,
                    keys[local_layer].permute(1, 0, 2).contiguous(),
                    values[local_layer].permute(1, 0, 2).contiguous(),
                )
            self._wrote = True
        self._write_time_ms += max(0.0, (time.monotonic() - start_s) * 1000.0)

    def ensure_written(self) -> None:
        if not self._wrote:
            raise ValueError("KV worker materializer returned without writing KV data")

    def _infer_geometry(self) -> KVCacheGeometry:
        first = self._kv_caches[0]
        if first.ndim != 5:
            raise ValueError(
                "KV target writer supports only 5D full-attention caches; got "
                f"shape={tuple(first.shape)}"
            )
        layout: str
        if int(first.shape[0]) == 2:
            layout = "kv_first"
            block_count = int(first.shape[1])
            block_size = int(first.shape[2])
            num_heads = int(first.shape[3])
            head_dim = int(first.shape[4])
        elif int(first.shape[1]) == 2:
            layout = "block_first"
            block_count = int(first.shape[0])
            block_size = int(first.shape[2])
            num_heads = int(first.shape[3])
            head_dim = int(first.shape[4])
        else:
            raise ValueError(
                "KV target writer cannot infer K/V axis from cache shape "
                f"{tuple(first.shape)}"
            )
        if block_size != self._block_size:
            raise ValueError(
                f"KV cache block size mismatch: expected {self._block_size}, "
                f"got {block_size} from cache shape {tuple(first.shape)}"
            )
        for block_id in self._target_spans[0].block_ids:
            if block_id >= block_count:
                raise ValueError(
                    f"target block id {block_id} exceeds KV cache block count "
                    f"{block_count}"
                )
        return KVCacheGeometry(
            kv_cache_group_count=len(self._target_spans),
            layer_count=len(self._kv_caches),
            block_size=block_size,
            num_kv_heads=num_heads,
            head_size=head_dim,
            dtype=str(first.dtype),
            device=str(first.device),
            cache_layout=layout,  # type: ignore[arg-type]
        )

    def _validate_cache_tensor(self, cache: torch.Tensor, layer_index: int) -> None:
        if str(cache.dtype) != self._geometry.dtype:
            raise ValueError(
                f"KV cache layer {layer_index} dtype mismatch: expected "
                f"{self._geometry.dtype}, got {cache.dtype}"
            )
        if str(cache.device) != self._geometry.device:
            raise ValueError(
                f"KV cache layer {layer_index} device mismatch: expected "
                f"{self._geometry.device}, got {cache.device}"
            )
        if cache.ndim != 5:
            raise ValueError(
                f"KV cache layer {layer_index} must be 5D, got {tuple(cache.shape)}"
            )
        if self._geometry.cache_layout == "kv_first":
            expected = (
                2,
                cache.shape[1],
                self._geometry.block_size,
                self._geometry.num_kv_heads,
                self._geometry.head_size,
            )
        else:
            expected = (
                cache.shape[0],
                2,
                self._geometry.block_size,
                self._geometry.num_kv_heads,
                self._geometry.head_size,
            )
        if tuple(cache.shape) != tuple(expected):
            raise ValueError(
                f"KV cache layer {layer_index} shape mismatch: expected layout "
                f"compatible with {expected}, got {tuple(cache.shape)}"
            )

    def _write_one_layer(
        self,
        cache: torch.Tensor,
        keys_tokens_first: torch.Tensor,
        values_tokens_first: torch.Tensor,
    ) -> None:
        span = self._target_spans[0]
        remaining = self._target_token_count
        src_offset = 0
        for block_id in span.block_ids:
            self._check_not_cancelled()
            take = min(self._geometry.block_size, remaining)
            if take < 0:
                raise ValueError("target token accounting became negative")
            if self._geometry.cache_layout == "kv_first":
                key_dst = cache[0, block_id]
                value_dst = cache[1, block_id]
            else:
                key_dst = cache[block_id, 0]
                value_dst = cache[block_id, 1]
            if take:
                key_dst[:take].copy_(keys_tokens_first[src_offset : src_offset + take])
                value_dst[:take].copy_(
                    values_tokens_first[src_offset : src_offset + take]
                )
            if take < self._geometry.block_size:
                key_dst[take:].zero_()
                value_dst[take:].zero_()
            remaining -= take
            src_offset += take
        if remaining != 0:
            raise ValueError(
                "target spans do not contain enough block slots for "
                f"{self._target_token_count} tokens"
            )

    def _check_not_cancelled(self) -> None:
        if self._cancelled:
            raise RuntimeError("KV target writer was cancelled")


def _normalize_layer_tensor(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 4 and int(tensor.shape[0]) == 1:
        tensor = tensor.squeeze(0)
    if tensor.ndim != 3:
        raise ValueError(
            f"{name} layer tensor must have shape (1, heads, tokens, dim) "
            f"or (heads, tokens, dim), got {tuple(tensor.shape)}"
        )
    return tensor


def _normalize_stacked_tensor(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 5 and int(tensor.shape[0]) == 1:
        tensor = tensor.squeeze(0)
    if tensor.ndim != 4:
        raise ValueError(
            f"{name} must have shape (layers, heads, tokens, dim) or "
            f"(1, layers, heads, tokens, dim), got {tuple(tensor.shape)}"
        )
    return tensor
