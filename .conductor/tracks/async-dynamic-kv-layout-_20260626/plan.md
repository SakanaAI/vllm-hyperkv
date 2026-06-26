# Track Plan: Async Dynamic KV Layout and Materialization

Status: complete.

Use `spec.md` as the behavior contract. This plan implements the experimental framework in small behavior slices, with raw-retention runtime integration first and async materialization as a core lifecycle/registry framework that a later out-of-tree HyperKV producer can drive.

## Change evidence (paths + snippets)

Every entry maps to approved scenarios in `spec.md`.

1. Request configuration and admission (scenarios 1, 2, 9)
   - `vllm/v1/kv_layout/config.py` parses `SamplingParams.extra_args["kv_memory"]` into `KVMemoryConfig` with strict key/type validation.
   - `vllm/v1/request.py` attaches `kv_memory_config` and `dynamic_kv_state` to generation requests only.
   - `vllm/v1/core/sched/scheduler.py` rejects unsupported dynamic-KV combinations before adding request state: prefix caching, speculative decoding, pipeline parallelism, encoder-decoder/pooling, prompt logprobs, prompt embeddings, multimodal prompt features, V2 runner, context parallelism, non-`FullAttentionSpec`, and mixed block sizes.

2. Core contracts, registry, and built-in policies (scenarios 1, 3, 4, 5, 7, 8, 9, 10)
   - `vllm/v1/kv_layout/interfaces.py` defines logical spans, physical spans, visible segments, retention plans, materialization intents/jobs/results, backpressure decisions, stats, and events.
   - `vllm/v1/kv_layout/registry.py` provides re-entrant policy/producer registration while preserving existing plugin boundaries.
   - `vllm/v1/kv_layout/policies.py` implements `none`, `prompt_sliding_tail`, and `periodic_raw_truncation`; built-ins retain prompt/prompt-anchor blocks and only truncate generated continuation blocks.

3. Virtual layout and manager state (scenarios 3, 4, 5, 7, 8, 10)
   - `vllm/v1/kv_layout/layout.py` validates committed `VirtualBlockTable` snapshots.
   - `vllm/v1/kv_layout/state.py` owns mutable per-request and materialization-job state for `DynamicKVLayoutManager`.
   - `vllm/v1/kv_layout/manager.py` tracks logical-block-to-physical-block mappings, visible token counts, epochs, pending worker updates, async job lifecycle, source leases, target reservations, materialization events/stats, backpressure decisions, stale-result rejection, and failure/cancel cleanup.
   - `DynamicKVLayoutManager.validate_retention_plan()` validates custom retention plans before any physical KV row replacement; this was added after review to preserve transactional raw-retention safety.

4. KV-cache manager primitives (scenarios 3, 5, 7, 8)
   - `vllm/v1/core/kv_cache_manager.py` allocates dynamic requests from `visible_token_count`, not logical `num_computed_tokens`, and exposes dynamic row replacement, reservation, source lease/release, and reserved-block cleanup.
   - `vllm/v1/core/kv_cache_coordinator.py` forwards those operations across KV cache groups with group-count validation.
   - `vllm/v1/core/single_type_kv_cache_manager.py` provides compact row replacement, reservation, and ref-counted lease/release primitives.

5. Scheduler integration (scenarios 2, 3, 4, 5, 6, 7, 8, 10)
   - `vllm/v1/core/sched/scheduler.py` initializes dynamic request state, updates dynamic layout accounting after scheduled tokens become computed, polls materialization results at step start, applies per-request backpressure, commits immediate raw-retention plans after decode outputs, starts materialization jobs, and cancels/clears dynamic jobs on preemption and finish.
   - `vllm/v1/core/sched/output.py` carries `layout_replaced_req_ids`, `kv_visible_tokens`, and `kv_layout_epochs` so workers can distinguish resident dynamic row rewrites from preemption resume.

6. Worker/model-runner integration (scenarios 3, 5, 8)
   - `vllm/v1/worker/gpu_input_batch.py` stores per-row `kv_visible_tokens` and `kv_layout_epoch`, moves/swap-clears those fields with batch rows, and keeps logical token lookup untouched.
   - `vllm/v1/worker/gpu_model_runner.py` replaces resident block-table rows for `layout_replaced_req_ids`, keeps logical `positions` from `num_computed_tokens`, computes compact `kv_slot_positions` from visible KV cursors, and uses visible KV lengths for attention `seq_lens`.
   - Review fix: `_resolve_kv_visible_tokens()` keeps non-dynamic async speculative decoding on the corrected GPU `num_computed_tokens` cursor while preserving compact visible cursors for dynamic rows.

7. Tests (scenarios 1-10)
   - `tests/v1/kv_layout/test_config.py`: config parsing and validation.
   - `tests/v1/kv_layout/test_policies.py`: built-in policy prompt anchoring, generated-tail retention, periodic cadence.
   - `tests/v1/kv_layout/test_layout.py`: virtual layout validation.
   - `tests/v1/kv_layout/test_manager.py`: raw-retention commits, transactional retention validation, source-token budget enforcement, async success/stale/failure paths, barrier backpressure, worst-active-job backpressure aggregation.
   - `tests/v1/kv_layout/test_scheduler_integration.py`: unsupported prefix-cache admission failure, raw-retention scheduler row replacement, malformed retention-plan request failure, per-request backpressure stall.
   - `tests/v1/kv_layout/test_worker_contracts.py`: resident row replacement, logical-vs-physical cursor split, non-dynamic async-spec visible cursor correction.
   - `tests/v1/core/test_single_type_kv_cache_manager.py`: dynamic row replacement, reservation, lease/release ref-count behavior.

8. Verification evidence
   - `git diff --check` → passed.
   - `ruff check vllm/v1/kv_layout tests/v1/kv_layout tests/v1/core/test_single_type_kv_cache_manager.py vllm/v1/request.py vllm/v1/core/sched/output.py vllm/v1/core/sched/scheduler.py vllm/v1/core/kv_cache_manager.py vllm/v1/core/kv_cache_coordinator.py vllm/v1/core/single_type_kv_cache_manager.py vllm/v1/worker/gpu_input_batch.py vllm/v1/worker/gpu_model_runner.py` → passed.
   - `.venv/bin/python -m compileall -q <same touched Python targets>` → passed.
   - Local: `.venv/bin/python -m pytest tests/v1/core/test_single_type_kv_cache_manager.py -q` → `9 passed`.
   - Local: `.venv/bin/python -m pytest tests/v1/simple_kv_offload/test_scheduler.py -q -k "scheduler"` → `15 passed`.
   - Local dynamic KV tests that do not construct scheduler passed; scheduler tests require Slurm/GPU after the local `.venv` was switched to CUDA and the login node reports `UnspecifiedPlatform`.
   - Slurm/H100: `pytest --confcutdir=tests/v1/kv_layout tests/v1/kv_layout -q` → `39 passed`.
   - Slurm/H100: `pytest tests/v1/worker/test_gpu_model_runner.py -q -k "update_states_new_request or update_states_request_resumed or update_states_no_changes"` → `3 passed, 29 deselected`.
   - Slurm/H100: `pytest tests/v1/core/test_scheduler.py -q -k "not async_scheduling_pp_allows_rescheduling_with_output_placeholders"` → `96 passed, 1 deselected`.
   - Slurm/H100, 2 GPUs: `pytest tests/v1/core/test_scheduler.py -q -k "async_scheduling_pp_allows_rescheduling_with_output_placeholders"` → `1 passed, 96 deselected`.
   - Slurm/H100 public API smoke: `.pi-tmp/e2e_dynamic_kv_smoke.py` with `LLM(model="facebook/opt-125m")` and `SamplingParams.extra_args={"kv_memory": {"policy": "prompt_sliding_tail", "policy_args": {"tail_tokens": 16}}}` generated 40 tokens successfully. The temporary script/log were removed.

9. Review and commit evidence
   - `codex-review` round 1 found three actionable issues: non-dynamic async-spec visible cursor drift, unenforced `max_uncommitted_source_tokens_per_request`, and raw-retention validation occurring after physical row replacement.
   - `codex-review` round 2 found raw-retention exceptions should fail requests cleanly and the unused `WAITING_FOR_KV_MATERIALIZATION` status contradicted the implemented backpressure behavior.
   - `codex-review` round 3 found multi-active-job backpressure aggregation and stale policy-hook docs.
   - Fixes are implemented in `gpu_model_runner.py`, `manager.py`, `scheduler.py`, `request.py`, `state.py`, tests, and docs. The final quick re-review returned: `No blocking findings.`
   - Implementation commit: `979323a6e feat(kv): add dynamic layout manager`.

## Phase 1: Configuration, registry, and contracts

- [x] Task: Resolve spec open questions into approved design decisions.
  - Evidence: `spec.md` now has an "Approved design decisions" section.
- [x] Task: Add experimental typed KV layout configuration parsing from `SamplingParams.extra_args` into `Request`.
  - Files: `vllm/v1/kv_layout/config.py`, `vllm/v1/request.py`
  - Scenarios: 1, 2, 9
- [x] Task: Add core data contracts for logical spans, visible segments, retention plans, materialization jobs/results, layout updates, and metrics.
  - Files: `vllm/v1/kv_layout/interfaces.py`
  - Scenarios: 3, 5, 7, 8, 10
- [x] Task: Add re-entrant policy/producer registry with built-in `none`, `prompt_sliding_tail`, and `periodic_raw_truncation` policies.
  - Files: `vllm/v1/kv_layout/registry.py`, `vllm/v1/kv_layout/policies.py`, `vllm/v1/kv_layout/__init__.py`
  - Scenarios: 1, 3, 4, 9

## Phase 2: Virtual layout and KV-cache manager primitives

- [x] Task: Implement `VirtualBlockTable` validation and block-granular logical block accounting.
  - Files: `vllm/v1/kv_layout/layout.py`
  - Scenarios: 3, 4, 8
- [x] Task: Add dynamic KV state and layout manager for per-request policy state, logical-block-to-physical-block mapping, visible-token accounting, epochs, pending worker updates, and counters.
  - Files: `vllm/v1/kv_layout/manager.py`, `vllm/v1/kv_layout/state.py`
  - Scenarios: 3, 4, 5, 7, 8, 10
- [x] Task: Add `KVCacheManager` primitives for dynamic requests: compact allocation length, full-block row replacement, invisible target reservation, source lease/release, and cleanup.
  - Files: `vllm/v1/core/kv_cache_manager.py`, `vllm/v1/core/kv_cache_coordinator.py`, `vllm/v1/core/single_type_kv_cache_manager.py`
  - Scenarios: 3, 5, 7, 8

## Phase 3: Scheduler integration for raw retention and lifecycle safety

- [x] Task: Validate dynamic-layout requests in `Scheduler.add_request` and fail fast for unsupported combinations.
  - Files: `vllm/v1/core/sched/scheduler.py`
  - Scenarios: 2
- [x] Task: Update dynamic layouts after scheduled tokens become computed, preserving logical transcript accounting separately from visible KV accounting.
  - Files: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/kv_layout/manager.py`
  - Scenarios: 1, 3, 4
- [x] Task: Apply immediate raw-retention policy decisions after accepted decode outputs, commit compact block layouts, and emit pending worker replacement updates.
  - Files: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/kv_layout/manager.py`
  - Scenarios: 3, 4
- [x] Task: Include full replacement block IDs, layout epochs, and visible-token counts in scheduler outputs when a committed layout update must be applied by workers.
  - Files: `vllm/v1/core/sched/output.py`, `vllm/v1/core/sched/scheduler.py`
  - Scenarios: 3, 4, 5, 8
- [x] Task: Clean up dynamic jobs/state on request finish/abort/preemption paths.
  - Files: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/kv_layout/manager.py`
  - Scenarios: 7, 8

## Phase 4: Worker/model-runner physical/logical position split

- [x] Task: Add worker-side cached request fields for visible KV tokens and layout epoch.
  - Files: `vllm/v1/worker/gpu_input_batch.py`, `vllm/v1/worker/gpu_model_runner.py`
  - Scenarios: 3, 5
- [x] Task: Replace worker block-table rows when scheduler marks a request as layout-replaced, using existing row-replacement machinery where possible.
  - Files: `vllm/v1/worker/gpu_model_runner.py`
  - Scenarios: 3, 4, 8
- [x] Task: Split model/token positions from cache slot positions in the V1 GPU model runner.
  - Files: `vllm/v1/worker/gpu_model_runner.py`
  - Scenarios: 3, 5
- [x] Task: Keep full logical transcript token lookup for sampling/output while using compact visible KV lengths for attention sequence lengths and slot mapping.
  - Files: `vllm/v1/worker/gpu_input_batch.py`, `vllm/v1/worker/gpu_model_runner.py`
  - Scenarios: 3, 5

## Phase 5: Async materialization framework

- [x] Task: Implement materialization manager lifecycle for source leases, invisible target reservations, success/failure/cancel results, epoch compatibility, and metrics.
  - Files: `vllm/v1/kv_layout/manager.py`, `vllm/v1/kv_layout/state.py`, `vllm/v1/core/kv_cache_manager.py`
  - Scenarios: 5, 7, 8, 10
- [x] Task: Implement barrier/overlap state accounting and backpressure decisions in the layout manager and scheduler hooks.
  - Files: `vllm/v1/kv_layout/manager.py`, `vllm/v1/core/sched/scheduler.py`, `vllm/v1/request.py`
  - Scenarios: 5, 6, 10
- [x] Task: Add a deterministic dummy producer for tests only, registered through the same producer protocol.
  - Files: `tests/v1/kv_layout/test_manager.py`
  - Scenarios: 5, 7, 9, 10

## Phase 6: Tests and verification

- [x] Task: Add unit tests for config parsing, registry behavior, built-in policies, virtual layout validation, and block rounding.
  - Files: `tests/v1/kv_layout/test_config.py`, `tests/v1/kv_layout/test_policies.py`, `tests/v1/kv_layout/test_layout.py`
  - Scenarios: 1, 2, 3, 4, 9
- [x] Task: Add KV-cache manager tests for row replacement, source leases, target reservations, failure cleanup, and stale epoch rejection.
  - Files: `tests/v1/kv_layout/test_manager.py`, `tests/v1/core/test_single_type_kv_cache_manager.py`
  - Scenarios: 3, 5, 7, 8
- [x] Task: Add scheduler tests for raw retention commits, barrier blocking, backpressure, and request cleanup-adjacent behavior.
  - Files: `tests/v1/kv_layout/test_scheduler_integration.py`, `tests/v1/kv_layout/test_manager.py`
  - Scenarios: 2, 3, 4, 5, 6, 7, 8, 10
- [x] Task: Add worker/model-runner unit tests for block-table replacement and position split helper behavior without requiring full GPU inference.
  - Files: `tests/v1/kv_layout/test_worker_contracts.py`
  - Scenarios: 3, 5
- [x] Task: Run targeted local tests for all new dynamic KV modules and nearest regression tests where the login-node environment supports them.
  - Commands/results: see Change evidence item 8.
- [x] Task: Run GPU smoke/integration if the local environment and Slurm allocation are available.
  - Commands/results: see Change evidence item 8.
- [x] Task: Run static checks for touched Python and docs files.
  - Commands/results: see Change evidence item 8.

## Phase 7: Review and completion sync

- [x] Task: Update `plan.md` Change evidence and `resume.md` with final implementation findings, assumptions, test results, and any deviations.
- [x] Task: Run `codex-review` on the spec, plan, resume, touched files, and Change evidence.
  - Multiple review rounds completed; final quick re-review returned no blocking findings.
- [x] Task: Fix straightforward review findings and rerun targeted verification.
- [x] Task: Commit implementation in reviewable commits and report local commit hashes.
  - Commit: `979323a6e feat(kv): add dynamic layout manager`.
- [x] Task: Mark the track complete only after implementation, tests, review, and completion sync pass.

## Notes / assumptions added during implementation planning

- The first runtime integration targets full-attention decoder-only V1 GPU model runner semantics. Dynamic-layout requests remain fail-fast for unsupported backends/features.
- Raw-retention runtime integration requires splitting logical model/token positions from compact KV slot positions in the worker. This is an implementation requirement, not optional polish.
- Async materialization can be lifecycle-tested with a dummy producer before a real HyperKV producer exists; HyperKV itself remains out-of-tree.
- Materialization source spans must be block-aligned in this first implementation; non-block-aligned source intents fail fast.
- Built-in policies return raw-retention plans only; async materialization is exercised through registered custom policies/producers and manager tests until a real out-of-tree producer exists.
- Slurm E2E smoke scripts must live on a shared/repo-visible path. `/tmp/pi-work` was not visible from at least one compute node.
