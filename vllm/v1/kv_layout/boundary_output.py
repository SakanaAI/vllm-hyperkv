# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal boundary-candidate preview contract for dynamic KV policies.

The rebuild branch exposes the candidate-aware policy seam used by HyperKV
without carrying the larger transactional boundary-output runtime from the old
patch stack. Policies may inspect this data, but the baseline scheduler still
commits sampled output through the normal vLLM path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class KVBoundaryCandidatePreview:
    """One candidate token preview passed to candidate-aware KV policies."""

    request_id: str
    request_instance_id: int
    layout_epoch: int
    token_id: int
    logprobs: Any = None
    worker_transaction_handle: str | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.request_instance_id < 0:
            raise ValueError("request_instance_id must be non-negative")
        if self.layout_epoch < 0:
            raise ValueError("layout_epoch must be non-negative")
        if self.token_id < 0:
            raise ValueError("token_id must be non-negative")
