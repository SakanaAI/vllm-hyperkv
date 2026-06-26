# Track Resume: Async Dynamic KV Layout and Materialization

Track id: `async-dynamic-kv-layout-_20260626`

## Canonical docs

- Spec: [./spec.md](./spec.md)
- Plan: [./plan.md](./plan.md)
- Metadata: [./metadata.json](./metadata.json)
- Design doc: [`docs/design/async_dynamic_kv_layout.md`](../../../docs/design/async_dynamic_kv_layout.md)

## Current state

Implementation is complete, verified, reviewed, and locally committed. Temporary `.pi-tmp/` smoke scripts/logs were removed.

Current branch:

- Repo: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`
- Branch: `hyperkv/v0.22.0`
- Ahead of origin by the prior docs commits:
  - `99fd75ab3 docs(kv): add async dynamic layout design`
  - `f2ca46fb3 docs(conductor): add async kv layout spec`
  - `c4df48b3f docs(conductor): approve async kv layout plan`

Implementation commit:

- `979323a6e feat(kv): add dynamic layout manager`

Completion sync:

- `plan.md` and this `resume.md` record final verification/review state.

## Implemented behavior

- Default/no-`kv_memory` requests preserve existing vLLM behavior.
- `SamplingParams.extra_args["kv_memory"]` is parsed into strict `KVMemoryConfig`.
- Dynamic KV requests fail early for unsupported first-slice combinations: prefix caching, speculative decoding, pipeline parallelism, encoder-decoder/pooling, prompt logprobs, prompt embeddings, multimodal prompt features, V2 model runner, context parallelism, non-`FullAttentionSpec`, and mixed KV block sizes.
- Built-in policies:
  - `none`
  - `prompt_sliding_tail`
  - `periodic_raw_truncation`
- Built-in retention policies keep raw prompt/prompt-anchor blocks and only evict generated continuation blocks at block granularity.
- `DynamicKVLayoutManager` owns dynamic request state, visible-token counts, layout epochs, pending worker updates, async source leases, target reservations, materialization jobs, stale/failure/cancel cleanup, events, stats, and backpressure decisions.
- `KVCacheManager`/coordinator/single-type managers provide dynamic row replacement, reservation, source lease/release, and cleanup primitives.
- Scheduler initializes, validates, updates, commits, polls, backpressures, and cleans up dynamic KV state.
- Worker/model-runner keeps logical model positions separate from compact KV slot positions:
  - `positions` use logical `num_computed_tokens`;
  - `kv_slot_positions` use compact visible KV cursor;
  - `seq_lens` use visible KV length;
  - full transcript token lookup remains logical.
- Async materialization is lifecycle-complete through typed producers/jobs/results and tests. Built-in policies do not start materialization yet; a future out-of-tree HyperKV producer can register through the same protocol.

## Review findings already fixed

A first `codex-review` pass found three actionable issues:

1. Non-dynamic async speculative decoding could use stale visible KV cursors after rejected drafts.
   - Fixed by `GPUModelRunner._resolve_kv_visible_tokens()`: normal rows whose visible cursor equals CPU computed cursor follow the corrected GPU computed cursor; dynamic rows keep their compact visible cursor. Dynamic KV requests still reject speculative decoding at scheduler admission.
   - Covered by `tests/v1/kv_layout/test_worker_contracts.py::test_non_dynamic_visible_cursor_follows_async_spec_correction`.
2. `max_uncommitted_source_tokens_per_request` was parsed but not enforced.
   - Fixed in `DynamicKVLayoutManager.start_materialization()` before producer lookup/reservation.
   - Covered by `tests/v1/kv_layout/test_manager.py::test_materialization_rejects_uncommitted_source_token_budget`.
3. Raw retention plan validation could happen after physical row replacement for malformed custom plans.
   - Fixed by `DynamicKVLayoutManager.validate_retention_plan()` and scheduler validation before `KVCacheManager.replace_dynamic_blocks()`.
   - Covered by `tests/v1/kv_layout/test_manager.py::test_retention_plan_validation_runs_before_physical_row_replace`.
4. Raw-retention exceptions could still crash `update_from_output`.
   - Fixed by wrapping the raw-retention branch and failing the affected request with `FINISHED_ERROR`.
   - Covered by `tests/v1/kv_layout/test_scheduler_integration.py::test_bad_retention_plan_fails_request_without_scheduler_crash`.
5. Barrier materialization docs/status contradicted the implemented backpressure path.
   - Fixed by removing the unused `WAITING_FOR_KV_MATERIALIZATION` status and documenting running-request backpressure semantics.
6. Backpressure considered only one active job even though more than one in-flight job can be configured.
   - Fixed by aggregating all active jobs, prioritizing barrier jobs, and otherwise acting on the max-lag job.
   - Covered by `tests/v1/kv_layout/test_manager.py::test_backpressure_uses_worst_active_materialization_job`.
7. The design doc advertised unimplemented policy observer hooks.
   - Fixed by documenting observer hooks as future work and keeping the current implementation core-event/stat based.

Final quick `codex-review` result: no blocking findings.

## Decisions / assumptions to carry forward

- Core vLLM owns validation, allocation, leases, block-table rewrites, commit, rollback/failure cleanup, and state mutation.
- Plugins/policies/producers return typed decisions/jobs/results and do not mutate `KVCacheManager`.
- HyperKV-specific naming/code stays out of core; this implementation uses generic dynamic KV layout/materialization terminology.
- First runtime target is V1 GPU runner, decoder-only text generation, full attention, one block size, no prefix caching, no speculative decoding for dynamic requests, no pipeline/context parallelism for dynamic requests, no prompt logprobs, no multimodal prompt embeddings.
- Block-granular retention is intentional. Prompt anchoring may retain a whole block that contains both final prompt tokens and early generated tokens.
- Retained raw KV keeps original logical/RoPE positions; physical cache compaction does not re-RoPE old K/V.
- Materialization source spans must be block-aligned in this first implementation; non-block-aligned source intents fail fast.
- Built-in policies currently return raw-retention plans only; async materialization is tested through registered custom producers/direct manager tests until a real out-of-tree producer exists.
- Public stable metrics are not added yet. Internal observability is `KVLayoutStats` plus `KVMaterializationEvent`.
- Slurm compute nodes can see repo-local files but did not see `/tmp/pi-work` in one smoke attempt; place E2E smoke scripts under a temporary repo-local directory and remove them before commit.

## Latest verification

Passed:

```bash
git diff --check

ruff check vllm/v1/kv_layout tests/v1/kv_layout tests/v1/core/test_single_type_kv_cache_manager.py vllm/v1/request.py vllm/v1/core/sched/output.py vllm/v1/core/sched/scheduler.py vllm/v1/core/kv_cache_manager.py vllm/v1/core/kv_cache_coordinator.py vllm/v1/core/single_type_kv_cache_manager.py vllm/v1/worker/gpu_input_batch.py vllm/v1/worker/gpu_model_runner.py

.venv/bin/python -m compileall -q vllm/v1/kv_layout tests/v1/kv_layout tests/v1/core/test_single_type_kv_cache_manager.py vllm/v1/request.py vllm/v1/core/sched/output.py vllm/v1/core/sched/scheduler.py vllm/v1/core/kv_cache_manager.py vllm/v1/core/kv_cache_coordinator.py vllm/v1/core/single_type_kv_cache_manager.py vllm/v1/worker/gpu_input_batch.py vllm/v1/worker/gpu_model_runner.py

.venv/bin/python -m pytest tests/v1/core/test_single_type_kv_cache_manager.py -q
# 9 passed

.venv/bin/python -m pytest tests/v1/simple_kv_offload/test_scheduler.py -q -k "scheduler"
# 15 passed

timeout 900s srun --partition=a3 --time=0-00:15:00 --gpus=1 /usr/bin/env PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m pytest --confcutdir=tests/v1/kv_layout tests/v1/kv_layout -q
# 39 passed

timeout 600s srun --partition=a3 --time=0-00:10:00 --gpus=1 /usr/bin/env PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m pytest tests/v1/worker/test_gpu_model_runner.py -q -k "update_states_new_request or update_states_request_resumed or update_states_no_changes"
# 3 passed, 29 deselected

timeout 900s srun --partition=a3 --time=0-00:15:00 --gpus=1 /usr/bin/env PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m pytest tests/v1/core/test_scheduler.py -q -k "not async_scheduling_pp_allows_rescheduling_with_output_placeholders"
# 96 passed, 1 deselected

timeout 900s srun --partition=a3 --time=0-00:15:00 --gpus=2 /usr/bin/env PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m pytest tests/v1/core/test_scheduler.py -q -k "async_scheduling_pp_allows_rescheduling_with_output_placeholders"
# 1 passed, 96 deselected

# Public API GPU smoke, temporary script removed after run:
timeout 1200s srun --partition=a3 --time=0-00:20:00 --gpus=1 --output=.pi-tmp/e2e_smoke.out --error=.pi-tmp/e2e_smoke.out /usr/bin/env PATH="$PWD/.venv/bin:$PATH" .venv/bin/python .pi-tmp/e2e_dynamic_kv_smoke.py
# generated_tokens == 40
```

Known local-login caveat:

- After reinstalling `.venv` as CUDA/precompiled vLLM, local scheduler tests that instantiate `DeviceConfig(device="auto")` fail on the login node with `UnspecifiedPlatform` because no GPU/NVML is available. The same dynamic scheduler tests pass under Slurm/H100. Do not add CPU fallback logic.

## Current blockers / open items

- No implementation blockers remain.
- No follow-up migration is required for existing requests because dynamic KV is opt-in through `SamplingParams.extra_args["kv_memory"]`.
- Do not push unless Tan explicitly asks.

## Resume steps

If this track is resumed later:

1. Start in repo root:
   - `/home/rujikorn_sakana_ai/research/vllm-hyperkv`
2. Check state:
   - `git status --short --branch --untracked-files=all`
3. Continue from commit `979323a6e` or later.

## .lat-md drift checks

- Last run: not applicable; this vLLM checkout does not currently have a `.lat-md/` directory.
- Commands: none.
- Notes: no lattice docs were edited or created.
