# Track Plan: Async Dynamic KV Layout and Materialization

Status: implementation approved.

Use `spec.md` as the behavior contract. This plan implements the experimental framework in small behavior slices, with raw-retention runtime integration first and async materialization as a core lifecycle/registry framework that a later out-of-tree HyperKV producer can drive.

## Change evidence (paths + snippets)

Append implementation evidence here as tasks complete. Every entry must map to one or more approved scenarios in `spec.md`.

## Phase 1: Configuration, registry, and contracts

- [x] Task: Resolve spec open questions into approved design decisions.
  - Evidence: `spec.md` now has an "Approved design decisions" section.
- [~] Task: Add experimental typed KV layout configuration parsing from `SamplingParams.extra_args` into `Request`.
  - Files: `vllm/v1/kv_layout/config.py`, `vllm/v1/request.py`
  - Scenarios: 1, 2, 9
- [ ] Task: Add core data contracts for logical spans, visible segments, retention plans, materialization jobs/results, layout updates, and metrics.
  - Files: `vllm/v1/kv_layout/interfaces.py`
  - Scenarios: 3, 5, 7, 8, 10
- [ ] Task: Add re-entrant policy/producer registry with built-in `none`, `prompt_sliding_tail`, and `periodic_raw_truncation` policies.
  - Files: `vllm/v1/kv_layout/registry.py`, `vllm/v1/kv_layout/policies.py`, `vllm/v1/kv_layout/__init__.py`
  - Scenarios: 1, 3, 4, 9

## Phase 2: Virtual layout and KV-cache manager primitives

- [ ] Task: Implement `VirtualBlockTable` validation and block-granular logical block accounting.
  - Files: `vllm/v1/kv_layout/layout.py`
  - Scenarios: 3, 4, 8
- [ ] Task: Add dynamic KV state and layout manager for per-request policy state, logical-block-to-physical-block mapping, visible-token accounting, epochs, pending worker updates, and counters.
  - Files: `vllm/v1/kv_layout/manager.py`
  - Scenarios: 3, 4, 5, 7, 8, 10
- [ ] Task: Add `KVCacheManager` primitives for dynamic requests: compact allocation length, full-block row replacement, invisible target reservation, source lease/release, and cleanup.
  - Files: `vllm/v1/core/kv_cache_manager.py`, `vllm/v1/core/kv_cache_coordinator.py`, `vllm/v1/core/single_type_kv_cache_manager.py`
  - Scenarios: 3, 5, 7, 8

## Phase 3: Scheduler integration for raw retention and lifecycle safety

- [ ] Task: Validate dynamic-layout requests in `Scheduler.add_request` and fail fast for unsupported combinations.
  - Files: `vllm/v1/core/sched/scheduler.py`
  - Scenarios: 2
- [ ] Task: Update dynamic layouts after scheduled tokens become computed, preserving logical transcript accounting separately from visible KV accounting.
  - Files: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/kv_layout/manager.py`
  - Scenarios: 1, 3, 4
- [ ] Task: Apply immediate raw-retention policy decisions after accepted decode outputs, commit compact block layouts, and emit pending worker replacement updates.
  - Files: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/kv_layout/manager.py`
  - Scenarios: 3, 4
- [ ] Task: Include full replacement block IDs, layout epochs, and visible-token counts in scheduler outputs when a committed layout update must be applied by workers.
  - Files: `vllm/v1/core/sched/output.py`, `vllm/v1/core/sched/scheduler.py`
  - Scenarios: 3, 4, 5, 8
- [ ] Task: Clean up dynamic jobs/state on request finish/abort/preemption paths.
  - Files: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/kv_layout/manager.py`
  - Scenarios: 7, 8

## Phase 4: Worker/model-runner physical/logical position split

- [ ] Task: Add worker-side cached request fields for visible KV tokens and layout epoch.
  - Files: `vllm/v1/worker/gpu_input_batch.py`, `vllm/v1/worker/gpu_model_runner.py`
  - Scenarios: 3, 5
- [ ] Task: Replace worker block-table rows when scheduler marks a request as layout-replaced, using existing resumed-request row-replacement machinery where possible.
  - Files: `vllm/v1/worker/gpu_model_runner.py`, `vllm/v1/worker/block_table.py`
  - Scenarios: 3, 4, 8
- [ ] Task: Split model/token positions from cache slot positions in the V1 GPU model runner.
  - Files: `vllm/v1/worker/gpu_model_runner.py`
  - Scenarios: 3, 5
- [ ] Task: Keep full logical transcript token lookup for sampling/output while using compact visible KV lengths for attention sequence lengths and slot mapping.
  - Files: `vllm/v1/worker/gpu_input_batch.py`, `vllm/v1/worker/gpu_model_runner.py`
  - Scenarios: 3, 5

## Phase 5: Async materialization framework

- [ ] Task: Implement materialization manager lifecycle for source leases, invisible target reservations, success/failure/cancel results, epoch compatibility, and metrics.
  - Files: `vllm/v1/kv_layout/materialization.py`, `vllm/v1/kv_layout/manager.py`, `vllm/v1/core/kv_cache_manager.py`
  - Scenarios: 5, 7, 8, 10
- [ ] Task: Implement barrier/overlap state accounting and backpressure decisions in the layout manager and scheduler hooks.
  - Files: `vllm/v1/kv_layout/manager.py`, `vllm/v1/core/sched/scheduler.py`, `vllm/v1/request.py`
  - Scenarios: 5, 6, 10
- [ ] Task: Add a deterministic dummy producer for tests only, registered through the same producer protocol.
  - Files: `tests/v1/kv_layout/` or test-local fixtures
  - Scenarios: 5, 7, 9, 10

## Phase 6: Tests and verification

- [ ] Task: Add unit tests for config parsing, registry behavior, built-in policies, virtual layout validation, and block rounding.
  - Files: `tests/v1/kv_layout/test_config.py`, `tests/v1/kv_layout/test_policies.py`, `tests/v1/kv_layout/test_layout.py`
  - Scenarios: 1, 2, 3, 4, 9
- [ ] Task: Add KV-cache manager tests for row replacement, source leases, target reservations, failure cleanup, and stale epoch rejection.
  - Files: `tests/v1/kv_layout/test_manager.py`
  - Scenarios: 3, 5, 7, 8
- [ ] Task: Add scheduler tests for raw retention commits, periodic cadence, barrier blocking, overlap lag accounting, backpressure, and request cleanup.
  - Files: `tests/v1/core/test_dynamic_kv_layout_scheduler.py`
  - Scenarios: 2, 3, 4, 5, 6, 7, 8, 10
- [ ] Task: Add worker/model-runner unit tests for block-table replacement and position split helper behavior without requiring GPU inference.
  - Files: `tests/v1/worker/test_dynamic_kv_layout.py`
  - Scenarios: 3, 5
- [ ] Task: Run targeted CPU tests for all new dynamic KV modules and nearest regression tests.
  - Commands:
    - `.venv/bin/python -m pytest tests/v1/kv_layout tests/v1/core/test_dynamic_kv_layout_scheduler.py tests/v1/worker/test_dynamic_kv_layout.py -v`
    - `.venv/bin/python -m pytest tests/v1/core/test_scheduler.py tests/v1/core/test_prefix_caching.py tests/v1/core/test_single_type_kv_cache_manager.py -q`
- [ ] Task: Run GPU smoke/integration if the local environment and Slurm allocation are available.
  - Command: `srun --partition=a3 --time=1-00:00:00 --gpus=1 uv run pytest <targeted-gpu-test> -v`
  - If unavailable or too slow, record the exact reason and retain CPU lifecycle coverage.
- [ ] Task: Run static checks for touched Python and docs files.
  - Commands:
    - `git diff --check`
    - `.venv/bin/python -m ruff check vllm/v1/kv_layout tests/v1/kv_layout tests/v1/core/test_dynamic_kv_layout_scheduler.py tests/v1/worker/test_dynamic_kv_layout.py`

## Phase 7: Review and completion sync

- [ ] Task: Update `plan.md` Change evidence and `resume.md` with final implementation findings, assumptions, test results, and any deviations.
- [ ] Task: Run `codex-review` on the spec, plan, resume, touched files, and Change evidence.
- [ ] Task: Fix straightforward review findings and rerun targeted verification.
- [ ] Task: Commit implementation in reviewable commits and report local commit hashes.
- [ ] Task: Mark the track complete only after implementation, tests, review, and completion sync pass.

## Notes / assumptions added during implementation planning

- The first runtime integration targets full-attention decoder-only V1 GPU model runner semantics. Dynamic-layout requests remain fail-fast for unsupported backends/features.
- Raw-retention runtime integration requires splitting logical model/token positions from compact KV slot positions in the worker. This is an implementation requirement, not optional polish.
- Async materialization can be lifecycle-tested with a dummy producer before a real HyperKV producer exists; HyperKV itself remains out-of-tree.
