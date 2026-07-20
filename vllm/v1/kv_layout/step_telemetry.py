# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional low-overhead JSONL telemetry for dynamic-KV throughput diagnosis.

The writer is environment-configured and disabled by default so production
serving keeps the stock hot path. Rows are sampled by step index to avoid making
JSONL I/O the bottleneck while benchmarking decode throughput.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_STEP_METRICS_PATH_ENV = "VLLM_DYNAMIC_KV_STEP_METRICS_PATH"
_STEP_METRICS_INTERVAL_ENV = "VLLM_DYNAMIC_KV_STEP_METRICS_INTERVAL"


@dataclass(slots=True)
class DynamicKVStepTelemetry:
    """Append sampled dynamic-KV step rows to a JSONL file.

    Key contracts:
    - Missing path disables telemetry.
    - ``interval`` samples by event-local step index; ``1`` records every row.
    - Rows keep a component-local append index for cross-event ordering.
    - I/O failures are logged once and then telemetry is disabled for the process.
    """

    path: Path | None
    interval: int = 1
    component: str = "unknown"
    step_index: int = 0
    event_step_indices: dict[str, int] = field(default_factory=dict)
    _disabled_after_error: bool = False

    @classmethod
    def from_env(cls, *, component: str) -> DynamicKVStepTelemetry:
        raw_path = os.environ.get(_STEP_METRICS_PATH_ENV)
        if not raw_path:
            return cls(path=None, component=component)
        raw_interval = os.environ.get(_STEP_METRICS_INTERVAL_ENV, "1")
        try:
            interval = int(raw_interval)
        except ValueError as exc:
            raise ValueError(
                f"{_STEP_METRICS_INTERVAL_ENV} must be a positive integer, "
                f"got {raw_interval!r}"
            ) from exc
        if interval <= 0:
            raise ValueError(
                f"{_STEP_METRICS_INTERVAL_ENV} must be a positive integer, "
                f"got {raw_interval!r}"
            )
        return cls(
            path=Path(raw_path).expanduser(), interval=interval, component=component
        )

    @property
    def enabled(self) -> bool:
        return self.path is not None and not self._disabled_after_error

    def append(self, event: str, fields: dict[str, Any]) -> None:
        if not self.enabled:
            return
        step_index = self.step_index
        self.step_index += 1
        event_step_index = self.event_step_indices.get(event, 0)
        self.event_step_indices[event] = event_step_index + 1
        if event_step_index % self.interval != 0:
            return
        assert self.path is not None
        row = {
            "event": event,
            "component": self.component,
            "step_index": step_index,
            "event_step_index": event_step_index,
            "time_s": time.time(),
            **fields,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        except Exception:
            self._disabled_after_error = True
            logger.exception(
                "Failed to append dynamic-KV step telemetry to %s; disabling writer.",
                self.path,
            )


__all__ = ["DynamicKVStepTelemetry"]
