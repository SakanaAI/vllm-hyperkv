# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for opt-in dynamic-KV step telemetry.

Key contracts:
- telemetry is disabled unless the JSONL path environment variable is present
- interval sampling avoids turning diagnostics into the decode bottleneck
- alternating event families are sampled independently
"""

from __future__ import annotations

import json

from vllm.v1.kv_layout.step_telemetry import DynamicKVStepTelemetry


def test_step_telemetry_disabled_without_path(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_DYNAMIC_KV_STEP_METRICS_PATH", raising=False)

    writer = DynamicKVStepTelemetry.from_env(component="scheduler")
    writer.append("event", {"value": 1})

    assert not writer.enabled
    assert writer.step_index == 0


def test_step_telemetry_writes_sampled_jsonl(tmp_path, monkeypatch) -> None:
    path = tmp_path / "steps.jsonl"
    monkeypatch.setenv("VLLM_DYNAMIC_KV_STEP_METRICS_PATH", str(path))
    monkeypatch.setenv("VLLM_DYNAMIC_KV_STEP_METRICS_INTERVAL", "2")

    writer = DynamicKVStepTelemetry.from_env(component="worker")
    writer.append("event", {"value": 1})
    writer.append("event", {"value": 2})
    writer.append("event", {"value": 3})

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [
        (row["event"], row["step_index"], row["event_step_index"], row["value"])
        for row in rows
    ] == [
        ("event", 0, 0, 1),
        ("event", 2, 2, 3),
    ]
    assert all(row["component"] == "worker" for row in rows)


def test_step_telemetry_samples_alternating_events_independently(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "steps.jsonl"
    monkeypatch.setenv("VLLM_DYNAMIC_KV_STEP_METRICS_PATH", str(path))
    monkeypatch.setenv("VLLM_DYNAMIC_KV_STEP_METRICS_INTERVAL", "2")

    writer = DynamicKVStepTelemetry.from_env(component="scheduler")
    for value in range(6):
        event = (
            "vllm_dynamic_kv_scheduler_step"
            if value % 2 == 0
            else "vllm_dynamic_kv_scheduler_update"
        )
        writer.append(event, {"value": value})

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["event"], row["event_step_index"], row["value"]) for row in rows] == [
        ("vllm_dynamic_kv_scheduler_step", 0, 0),
        ("vllm_dynamic_kv_scheduler_update", 0, 1),
        ("vllm_dynamic_kv_scheduler_step", 2, 4),
        ("vllm_dynamic_kv_scheduler_update", 2, 5),
    ]
    assert [row["step_index"] for row in rows] == [0, 1, 4, 5]


def test_step_telemetry_rejects_invalid_interval(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_DYNAMIC_KV_STEP_METRICS_PATH", "/tmp/steps.jsonl")
    monkeypatch.setenv("VLLM_DYNAMIC_KV_STEP_METRICS_INTERVAL", "0")

    try:
        DynamicKVStepTelemetry.from_env(component="worker")
    except ValueError as exc:
        assert "VLLM_DYNAMIC_KV_STEP_METRICS_INTERVAL" in str(exc)
    else:  # pragma: no cover - explicit failure without pytest.raises import
        raise AssertionError("expected invalid interval to fail")
