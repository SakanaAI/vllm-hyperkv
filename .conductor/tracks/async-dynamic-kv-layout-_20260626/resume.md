# Track Resume: Async Dynamic KV Layout and Materialization

Track id: `async-dynamic-kv-layout-_20260626`

## Canonical docs

- Spec: [./spec.md](./spec.md)
- Plan: [./plan.md](./plan.md)
- Metadata: [./metadata.json](./metadata.json)
- Design doc: [`../../../docs/design/async_dynamic_kv_layout.md`](../../../docs/design/async_dynamic_kv_layout.md)

## Current state

Tan approved the spec defaults with one clarification: the first sliding-window and truncation baselines apply to generated KV only and keep raw prompt anchor blocks. The spec has been updated with approved design decisions. The implementation plan has been drafted and implementation has started.

No runtime code has been committed for the implementation yet.

## Active phase / task

- Phase: Phase 1 — Configuration, registry, and contracts
- Active task: Add experimental typed KV layout configuration parsing from `SamplingParams.extra_args` into `Request`.

## Last completed step

- Converted the spec's open questions into approved design decisions.
- Wrote the concrete implementation plan in `plan.md`.

## Progress log

- 2026-06-26 21:43 JST — Created Conductor project scaffold and track `async-dynamic-kv-layout-_20260626`; drafted the behavior spec corresponding to `docs/design/async_dynamic_kv_layout.md`; left the implementation plan pending spec approval.
- 2026-06-26 22:00 JST — Tan approved the spec defaults and clarified generated-only retention with raw prompt anchors. Updated `spec.md` and drafted `plan.md`. Implementation has started at Phase 1.

## Accepted behaviors currently in scope

Approved behaviors:

- default vLLM behavior remains unchanged when dynamic KV is disabled;
- unsupported dynamic-layout feature combinations fail early;
- `prompt_sliding_tail` retains prompt anchor blocks plus generated tail blocks;
- `periodic_raw_truncation` commits only at trigger boundaries;
- async overlap mode continues decode against raw KV until commit and records lag;
- async barrier mode blocks only the affected request;
- failed/cancelled producers leave raw layout valid and clean up resources;
- stale job results cannot commit;
- plugins register constrained policies/producers without cache-manager mutation access;
- backpressure prevents unbounded overlap lag.

## Decisions / non-goals

- Core vLLM owns validation, allocation, leases, block-table rewrites, commit, rollback, and cleanup.
- Plugins return typed plans/jobs/results and receive constrained views only.
- HyperKV-specific code stays out of core vLLM.
- First implementation is block-granular, decoder-only text, V1 GPU runner, original logical model positions, no prefix caching, no speculative decoding, no pipeline parallelism, no prompt logprobs, and no multimodal prompt embeddings.
- Sliding/truncation baselines keep raw prompt anchor blocks and apply retention to generated KV only.

## Deviations from approved spec/plan

- None so far.

## Blockers / risks

- Splitting logical model/token positions from compact KV slot positions touches GPU model-runner hot-path code and needs focused tests.
- Full GPU inference verification may require Slurm allocation; CPU tests can prove lifecycle and scheduler/worker metadata behavior but not full CUDA kernel behavior.

## Latest review outcome

- Status: not reviewed
- Findings / fixes: none

## Setup / prerequisites

- Working directory: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`
- Branch: `hyperkv/v0.22.0`
- Use `uv` / `.venv` for Python commands per `AGENTS.md`.
- GPU-dependent runtime tests require Slurm scheduling.

## Where to pick up (next steps)

1. Implement `vllm/v1/kv_layout/config.py`, `interfaces.py`, `registry.py`, and `policies.py`.
2. Wire parsed config into `vllm/v1/request.py`.
3. Add unit tests under `tests/v1/kv_layout/` for config and policies.

## Verification commands

From repo root:

- `git status --short --branch`
- `git diff --check`
- `.venv/bin/python -m pytest tests/v1/kv_layout -v`
- `.venv/bin/python -m ruff check vllm/v1/kv_layout tests/v1/kv_layout`

## .lat-md drift checks

- Last run: not applicable; this vLLM checkout does not currently have a `.lat-md/` directory.
- Commands: none
- Notes: no lattice docs were edited or created.
