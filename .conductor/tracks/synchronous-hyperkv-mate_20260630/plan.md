# Track Plan: Synchronous HyperKV Materialization for vLLM Generation

Status: implementation in progress.

Use `spec.md` as the behavior contract. Tan approved this plan on 2026-06-30; implementation is underway.

This track spans two repos:

- vLLM fork: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`
  - Owns generic core contracts, registry, scheduler/worker transport, worker-local materialization executor, and safe KV block writer.
- RCM repo: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine`
  - Owns HyperKV plugin implementation, checkpoint/config loading, reasoning-aware policy, and eval/smoke integration.

Keep the dependency direction one-way: RCM imports vLLM dynamic-KV contracts; vLLM imports no RCM code.

## Change evidence (paths + snippets)

Append entries during implementation. Every entry must map to scenarios in `spec.md`.

Suggested format:

- `path/to/file.py` — scenario(s), short note.

- `vllm/v1/kv_layout/interfaces.py` — scenarios 1, 3, 7, 10; added generic worker materializer, target writer, command alias, geometry, memory snapshot, and performance stats contracts without HyperKV-specific names.

```text
class KVWorkerMaterializer(Protocol): ...
class KVTargetBlockWriter(Protocol): ...
KVMaterializationCommand: TypeAlias = KVMaterializationJob
```

- `vllm/v1/kv_layout/registry.py` — scenario 7; added worker-materializer registration and lookup while preserving legacy scheduler-side producers for compatibility tests only.

```text
register_worker_materializer(...)
get_worker_materializer(...)
registered_worker_materializers()
```

- `vllm/v1/kv_layout/manager.py` — scenarios 1, 2, 4, 7, 9, 10; split materialization start into reservation/job creation plus pending worker dispatch, and added worker result ingestion through `handle_materialization_results(...)`.

```text
take_pending_worker_commands()
handle_materialization_results(...)
```

- `vllm/v1/core/sched/output.py`, `vllm/v1/outputs.py`, `vllm/v1/core/sched/scheduler.py` — scenarios 1, 2, 9, 10; scheduler output now carries materialization commands and model-runner output carries typed worker results that the scheduler validates and commits/fails.

```text
SchedulerOutput.kv_materialization_commands
ModelRunnerOutput.kv_materialization_results
```

- `vllm/v1/worker/kv_block_writer.py` — scenarios 2, 3, 7; added a constrained target-block writer for unquantized 5D full-attention KV cache tensors with shape/dtype/device/block validation and deterministic final-block zeroing.

- `vllm/v1/worker/kv_materialization.py`, `vllm/v1/worker/gpu_model_runner.py` — scenarios 1, 2, 3, 6, 7, 10; added a worker-local single-active-job executor, source-token slicing from `CachedRequestState`, result polling on no-forward steps, cleanup on finish/preemption, and integration into `GPUModelRunner`.

- `tests/v1/kv_layout/test_registry.py`, `test_manager.py`, `test_kv_block_writer.py`, `test_worker_materialization.py` — scenarios 1, 2, 3, 7, 9, 10; added regression coverage for worker-materializer registry semantics, command dispatch/commit, writer validation, and executor source-token/writer behavior.

```text
.venv/bin/python -m pytest tests/v1/kv_layout/test_config.py tests/v1/kv_layout/test_manager.py tests/v1/kv_layout/test_registry.py tests/v1/kv_layout/test_kv_block_writer.py tests/v1/kv_layout/test_worker_materialization.py tests/v1/kv_layout/test_worker_contracts.py -q --confcutdir=tests/v1/kv_layout
# 31 passed
```

- `vllm/v1/worker/gpu_input_batch.py`, `vllm/v1/worker/gpu_model_runner.py`, `tests/v1/kv_layout/test_worker_contracts.py` — scenarios 1, 2, 4, 10; fixed async-scheduling source-token repair for dynamic-KV requests so worker materializers see generated token IDs instead of `-1` placeholders.

- `vllm/v1/kv_layout/manager.py`, `vllm/v1/kv_layout/state.py`, `tests/v1/kv_layout/test_manager.py` — scenarios 1, 2, 4, 9; after non-block-aligned materialized tails, raw logical blocks remain visible for layout accounting but are not exposed as source-addressable retained blocks until whole-block source mapping is safe.

- RCM `src/ctx_to_lora/vllm_plugins/hyperkv/`, `pyproject.toml`, and plugin tests — scenarios 4, 5, 7, 8, 9, 10; implemented the out-of-tree HyperKV plugin, strict config parsing, reasoning policy, checkpoint compatibility checks, worker materializer, and entry-point registration. Commit: `76e55dcf feat(vllm): add hyperkv dynamic kv plugin`.

- RCM `scripts/smoke/vllm_hyperkv_materialization.py`, `scripts/.lat-md/index.md`, and HyperKV materializer metrics hooks — scenarios 4, 10; added standalone V1 vLLM smoke with JSONL materialization metrics and summary artifacts. Commit: `bcb690e2 feat(vllm): add hyperkv materialization smoke`.

```text
Slurm/H100 smoke artifact: /home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-smoke/qwen3-06b-source32/summary.json
materialization_event_count=4, generated_token_count=192, materialization_reusable_kv_blocks_estimate=4, tokens_per_second=22.4367
```

- RCM `src/ctx_to_lora/eval/vllm_dynamic_kv_eval.py`, `src/ctx_to_lora/eval/runner.py`, `src/ctx_to_lora/configs/hydra.py`, and eval tests — scenario 10; added checkpoint-only `generation_backend="vllm_dynamic_kv"`, exact-token vLLM prompt generation, `SamplingParams.extra_args["kv_memory"]` policy payloads, materialization JSONL sidecar ingestion, standard generated-text JSONL/result JSON/CSV artifact writing, and summary metrics for events, reusable KV blocks, source/target tokens, materialization latency, elapsed time, and token/sec. Commit: `cdb72837 feat(eval): add vllm dynamic kv backend`.

- RCM `src/ctx_to_lora/vllm_plugins/hyperkv/policy.py` and `tests/test_vllm_hyperkv_policy.py` — scenarios 4, 5, 10; fixed reasoning-marker handling so markers already present in eval prompts/context do not disable generated-reasoning compression. Only markers generated by the request stop future materialization. This was required for Countdown-style eval prompts that include legacy reasoning in context. Commit: `4a065213 fix(vllm): ignore prompt reasoning markers`.

- RCM `src/ctx_to_lora/eval/vllm_dynamic_kv_eval.py` — scenarios 9, 10; eval backend sets `VLLM_WORKER_MULTIPROC_METHOD=spawn` before importing vLLM because `run_eval` touches CUDA backend state before backend dispatch and vLLM's default forked engine process cannot safely inherit that state.

```text
Slurm/H100 eval smoke artifact: /home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-eval-smoke/qwen3-06b-countdown-20260630-105353/
materialization_events=4, generated_token_count=192, reusable_kv_blocks_estimate=4, source_token_count=128, target_token_count=4, tokens_per_second=18.0833
per-row generated_text metadata: each of 2 rows has generation_backend="vllm_dynamic_kv", vllm_generated_token_count=96, vllm_hyperkv_materialization_events=2, reusable_kv_blocks_estimate=2
```

- Codex review found four actionable safety gaps: worker setup exceptions could escape before typed rollback results; HyperKV model/checkpoint identity was not validated against the vLLM-loaded model; `commit_mode="overlap"` was still accepted by the sync plugin; and non-block-multiple `source_chunk_tokens` were silently rounded. It also noted missing CUDA free/total snapshots and requested scheduler integration verification on GPU.

- vLLM `vllm/v1/worker/kv_materialization.py`, `vllm/v1/kv_layout/interfaces.py`, and `tests/v1/kv_layout/test_worker_materialization.py` — scenarios 2, 3, 7, 9, 10; setup-time writer/materializer/source-token failures now become typed failed `KVMaterializationResult` objects, CUDA memory snapshots include free/total bytes, and worker tests cover source-token and writer setup failures before target mutation. Commit: `16a2b9d4d fix(kv): return typed materialization setup failures`.

- RCM `src/ctx_to_lora/vllm_plugins/hyperkv/{checkpoint,config,materializer,policy}.py` and plugin tests — scenarios 4, 5, 7, 8, 9, 10; materializers now validate the vLLM-loaded model against the checkpoint/target model before loading/writing, checkpoint target overrides must match checkpoint base identity, the sync plugin rejects `commit_mode="overlap"`, `source_chunk_tokens` must be a multiple of the vLLM block size, and materialization metrics include CUDA free/total fields. Commit: `a995d79d fix(vllm): harden hyperkv materialization validation`.

```text
Post-review Slurm/H100 eval smoke artifact: /home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-eval-smoke/qwen3-06b-countdown-reviewfix-20260630-112752/
materialization_events=4, generated_token_count=192, reusable_kv_blocks_estimate=4, source_token_count=128, target_token_count=4, tokens_per_second=18.7746
per-row generated_text metadata: each of 2 rows has generation_backend="vllm_dynamic_kv", vllm_generated_token_count=96, vllm_hyperkv_materialization_events=2, reusable_kv_blocks_estimate=2
materialization metrics memory snapshots include cuda_memory_allocated_bytes, cuda_memory_reserved_bytes, cuda_memory_free_bytes, cuda_memory_total_bytes, and device
```

## Phase 0: Approval and baseline audit

- [x] Task: Confirm the approved spec decisions are captured.
  - File: `.conductor/tracks/synchronous-hyperkv-mate_20260630/spec.md`
  - Decisions captured: original live-text positions first; both HyperKV cache logical size modes; blockwise causal-token target; block-aligned source spans by delaying; in-process worker-local materializer; fail-fast materialization failure; standalone smoke before RCM eval; batch requests functional; no global barrier; VRAM/TPS metrics; HyperKV out-of-tree plugin.
- [x] Task: Get explicit approval for this implementation plan before coding.
- [x] Task: Audit the current vLLM worker output/result path and record exact result-carrier files in Change evidence.
  - Starting files: `vllm/v1/worker/gpu_model_runner.py`, `vllm/v1/outputs.py`, `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/sched/output.py`.
  - Decision to produce: where `KVMaterializationResult` should travel from worker to scheduler without abusing token-output structures.
- [x] Task: Audit the current RCM HyperKV checkpoint/load path and record exact callable boundaries in Change evidence.
  - Starting files: `src/ctx_to_lora/eval/interleaved_hyperkv.py`, `src/ctx_to_lora/modeling/hypernet/modulator_kv.py`, `src/ctx_to_lora/modeling/hypernet/components/hyperkv.py`, model/checkpoint loading helpers under `src/ctx_to_lora/modeling/`.
  - Decision to produce: minimal modulator/context-encoder load path for a worker materializer without loading a second base model.

## Phase 1: Generic core contracts and registry in vLLM

- [x] Task: Extend `vllm/v1/kv_layout/interfaces.py` with worker-materialization contracts.
  - Add dataclasses/protocols with precise validation:
    - `KVCacheGeometry` or equivalent cache shape/dtype/device descriptor.
    - `KVMaterializationCommand` if distinct from `KVMaterializationJob` for scheduler-to-worker transport.
    - `KVMaterializationContext` exposing request/job IDs, source logical span, source token IDs, target spans/writer, cache geometry, model identity, dtype/device, and materializer args.
    - `KVTargetBlockWriter` protocol or concrete writer facade.
    - `KVWorkerMaterializer` protocol with `name`, `supports(...)`, `submit(...)` or `start(...)`, `poll(...)`, `cancel(...)`, and `cleanup_request(...)` semantics.
    - `KVRuntimeMemorySnapshot` and `KVMaterializationPerformanceStats` or equivalent metrics payload.
  - Scenarios: 1, 3, 7, 10.
- [x] Task: Decide whether to retire scheduler-side `KVSegmentProducer` for real materialization or keep it only for compatibility tests.
  - Preferred direction: one canonical worker-materializer path for materialization jobs; update dummy lifecycle tests to use fake worker materializers where feasible.
  - Files: `vllm/v1/kv_layout/interfaces.py`, `vllm/v1/kv_layout/manager.py`, `tests/v1/kv_layout/test_manager.py`.
  - Scenarios: 1, 2, 7.
- [x] Task: Extend `vllm/v1/kv_layout/registry.py` with `register_worker_materializer(...)`, `get_worker_materializer(...)`, and `registered_worker_materializers()`.
  - Preserve re-entrant same-object registration and deterministic conflicting duplicate failure.
  - Keep names generic; no HyperKV-specific core names.
  - Scenarios: 7.
- [x] Task: Add registry/config tests.
  - Files: `tests/v1/kv_layout/test_config.py`, `tests/v1/kv_layout/test_manager.py` or new `tests/v1/kv_layout/test_registry.py` if cleaner.
  - Prove unknown materializer fails, duplicate registration semantics, and request configs can carry materializer names through `policy_args` or approved materializer field.
  - Scenarios: 7, 9.

## Phase 2: Scheduler and layout-manager transport for worker jobs

- [x] Task: Refactor `DynamicKVLayoutManager.start_materialization(...)` into a create/dispatch lifecycle.
  - File: `vllm/v1/kv_layout/manager.py`.
  - Requirements:
    - validate intent;
    - lease source blocks;
    - reserve target blocks;
    - create `KVMaterializationJob` / command;
    - mark job pending worker dispatch;
    - do not mutate visible layout until worker success result is validated.
  - Scenarios: 1, 2, 4, 7.
- [x] Task: Add pending worker materialization commands to scheduler output.
  - Files: `vllm/v1/core/sched/output.py`, `vllm/v1/core/sched/scheduler.py`.
  - Requirements:
    - command includes job ID, request ID, base epoch, source span, source/target physical spans, target token count, materializer name, materializer args, and cache/position metadata;
    - command is sent only to the worker that owns the request state;
    - command is not resent after worker acknowledgement unless retry semantics are explicitly added.
  - Scenarios: 1, 2.
- [x] Task: Add worker result ingestion in scheduler.
  - Files: `vllm/v1/core/sched/scheduler.py` plus the audited worker-output carrier.
  - Requirements:
    - validate request ID, job ID, base epoch, and active job state;
    - commit success at scheduler boundary;
    - fail request by default on materializer failure;
    - release source/target resources on failure/stale/abort/preemption;
    - record materialization metrics and memory/speed payloads.
  - Scenarios: 2, 3, 4, 9, 10.
- [x] Task: Preserve per-request barrier semantics with batch requests.
  - Files: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/kv_layout/manager.py`.
  - Requirements:
    - affected request is skipped while a barrier job is pending;
    - independent requests remain schedulable;
    - no global barrier flag is introduced;
    - one worker may queue multiple request jobs without scheduler state corruption.
  - Scenarios: 6.
- [x] Task: Add scheduler tests for command dispatch, result commit/failure/stale cleanup, and batch request behavior.
  - Files: `tests/v1/kv_layout/test_scheduler_integration.py`, `tests/v1/kv_layout/test_manager.py`.
  - Scenarios: 1, 2, 3, 6, 9.

## Phase 3: Worker-local executor and safe KV target writer in vLLM

- [x] Task: Add a core-owned target-block writer/view.
  - New file candidate: `vllm/v1/worker/kv_block_writer.py`.
  - Requirements:
    - wrap reserved target block IDs and vLLM KV cache tensors;
    - validate layer count, KV head count, head dim, dtype, device, block size, target token count, cache group count, and final partial block behavior;
    - write generated K/V tensors into target blocks;
    - zero unused final-block slots deterministically;
    - expose no allocator/free/rewrite methods.
  - Scenarios: 2, 3, 7.
- [x] Task: Add a worker-local materialization executor.
  - New file candidate: `vllm/v1/worker/kv_materialization.py`.
  - Requirements:
    - own materializer instances resolved through `KVLayoutRegistry.get_worker_materializer(...)`;
    - accept commands from scheduler output;
    - build `KVMaterializationContext` using worker `CachedRequestState`, token slices, cache geometry, and target writer;
    - run one active materialization job per worker initially and queue additional jobs;
    - use a worker-local background executor/thread and CUDA stream/event when needed so independent requests remain functional;
    - poll completion without global CUDA synchronization in the normal decode loop;
    - convert exceptions into failed `KVMaterializationResult` objects;
    - cleanup per-request materializer state on finish/abort/preemption.
  - Scenarios: 1, 2, 3, 6, 7, 10.
- [x] Task: Integrate materialization executor into `GPUModelRunner`.
  - File: `vllm/v1/worker/gpu_model_runner.py`.
  - Requirements:
    - apply scheduler materialization commands before/around attention metadata preparation as appropriate;
    - keep token lookup from full transcript;
    - keep `positions` as original/logical for live generated tokens;
    - keep compact `kv_slot_positions` for cache slots;
    - include worker materialization results in model-runner output;
    - ensure finished/preempted requests call materializer cleanup.
  - Scenarios: 1, 2, 6, 7.
- [x] Task: Add worker/writer tests.
  - Files: `tests/v1/kv_layout/test_worker_contracts.py` and new `tests/v1/kv_layout/test_kv_block_writer.py` if useful.
  - Tests:
    - good deterministic fake write succeeds;
    - wrong layer/head/head_dim/dtype/device/length fails;
    - source token IDs are sliced from `CachedRequestState` by logical span;
    - executor queues jobs and returns results;
    - cleanup drops per-request state.
  - Scenarios: 2, 3, 6, 7.

## Phase 4: RCM HyperKV plugin package

- [x] Task: Add RCM plugin package skeleton.
  - Repo: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine`.
  - New package candidate: `src/ctx_to_lora/vllm_plugins/hyperkv/`.
  - Files:
    - `__init__.py` registration entrypoint;
    - `config.py` strict config dataclasses/parsing;
    - `policy.py` reasoning-aware `HyperKVReasoningPolicy`;
    - `materializer.py` `HyperKVSyncMaterializer`;
    - `checkpoint.py` checkpoint/modulator loading and compatibility checks;
    - `state.py` per-request incremental HyperKV state;
    - `metrics.py` metadata helpers.
  - Scenarios: 4, 5, 7, 8, 9, 10.
- [x] Task: Add plugin entry-point registration.
  - File: RCM `pyproject.toml` or the project’s current packaging entry point surface after audit.
  - Register through `vllm.general_plugins` first.
  - Ensure registration is cheap and does not load checkpoints at import/registration time.
  - Scenarios: 7, 9.
- [x] Task: Implement strict HyperKV plugin config parsing.
  - File: `src/ctx_to_lora/vllm_plugins/hyperkv/config.py`.
  - Required fields include materializer name, checkpoint path, `reasoning_chunk_tokens`, `num_gen_kv_tokens_per_ctx`, `cache_logical_size`, live-text position mode, reasoning marker IDs, chunk prefix/suffix IDs, live tail, and block-alignment policy.
  - Validation:
    - `cache_logical_size` is `compressed` or `original`;
    - live-text position mode must be original/raw for phase 2;
    - chunk/source span settings must permit block-aligned materialization;
    - failure policy is fail-fast.
  - Scenarios: 5, 8, 9.
- [x] Task: Implement `HyperKVReasoningPolicy`.
  - File: `src/ctx_to_lora/vllm_plugins/hyperkv/policy.py`.
  - Requirements:
    - prompt KV is never compressed;
    - only generated reasoning spans are eligible;
    - delay until block-aligned source span is available;
    - hold back trailing marker prefixes;
    - stop after full reasoning-end marker;
    - retain configured live generated tail;
    - emit `KVMaterializationIntent(commit_mode="barrier")` with materializer args and metadata.
  - Scenarios: 4, 5, 6, 8.
- [x] Task: Implement HyperKV checkpoint/modulator loader.
  - File: `src/ctx_to_lora/vllm_plugins/hyperkv/checkpoint.py`.
  - Requirements:
    - load only modulator/context-encoder components needed for compression where possible;
    - avoid second full base model copy unless audit proves unavoidable;
    - validate base model identity, layer count, KV heads, head dim, dtype support, blockwise causal-token support, `num_gen_kv_tokens_per_ctx`, and cache logical size support;
    - lazy-load per worker/materializer, not at plugin registration.
  - Scenarios: 4, 9.
- [x] Task: Implement `HyperKVSyncMaterializer`.
  - File: `src/ctx_to_lora/vllm_plugins/hyperkv/materializer.py`.
  - Requirements:
    - obtain source token IDs from `KVMaterializationContext`;
    - wrap source tokens with configured prefix/suffix;
    - compute context features via plugin-owned `ctx_encoder`/modulator inside the worker;
    - maintain per-request `IncrementalHyperKVState` for blockwise causal-token mode;
    - support `cache_logical_size="compressed"` and `"original"` while keeping live text original;
    - write generated K/V through the core target writer;
    - return metadata including checkpoint identity, compression path, chunk index, source span, target token count, cache logical size, latency, and memory/speed snapshots.
  - Scenarios: 4, 8, 10.
- [x] Task: Add RCM plugin tests.
  - Candidate files: `tests/test_vllm_hyperkv_plugin_config.py`, `tests/test_vllm_hyperkv_policy.py`, and materializer smoke tests gated for GPU if needed.
  - Test only meaningful behavior: config validation, marker/holdback/block-alignment policy decisions, unsupported checkpoint/config failures, and fake context materializer wiring.
  - Scenarios: 5, 8, 9.

## Phase 5: Standalone vLLM smoke and RCM eval backend

- [x] Task: Add a standalone smoke script for vLLM HyperKV materialization.
  - Repo decision after audit: either RCM `scripts/smoke/vllm_hyperkv_materialization.py` or a temporary `.pi-tmp/` script for early manual validation before committing a reusable smoke.
  - Requirements:
    - instantiate vLLM fork with plugin enabled;
    - run a tiny Countdown-like prompt;
    - force at least one block-aligned compression event;
    - assert at least one successful materialization commit;
    - write a small JSON artifact with decoded text, materialization events, memory snapshots, and TPS metrics.
  - Scenarios: 4, 10.
- [x] Task: Add an RCM vLLM eval backend for Countdown/LinSys/AIME.
  - Repo: RCM.
  - Candidate files after audit: `src/ctx_to_lora/eval/vllm_dynamic_kv_eval.py`, `src/ctx_to_lora/eval/runner.py`, `src/ctx_to_lora/eval/request.py`, `scripts/run_eval.py` only if CLI/config routing needs it.
  - Requirements:
    - preserve existing decoded output and metric semantics;
    - route generation through vLLM `LLM.generate` with `SamplingParams.extra_args["kv_memory"]`;
    - reject unsupported checkpoint/eval combinations before launching long jobs;
    - carry materialization metadata into decoded artifacts.
  - Scenarios: 10.
- [x] Task: Add small eval fixtures/tests for artifact schema.
  - Candidate files: RCM eval tests after audit.
  - Prove decoded text/metrics/materialization metadata fields exist for a mocked or tiny vLLM backend.
  - Scenarios: 10.

## Phase 6: Observability and metrics

- [x] Task: Add core materialization memory/speed metrics payloads.
  - Files: `vllm/v1/kv_layout/interfaces.py`, `vllm/v1/kv_layout/manager.py`, worker executor files.
  - Metrics:
    - source/target/net block counts;
    - estimated reusable KV bytes before/after;
    - CUDA free/total, allocated, reserved before/after;
    - peak temporary memory if measurable;
    - compression source tokens/sec;
    - compression target KV tokens/sec;
    - barrier wait milliseconds.
  - Scenarios: 10.
- [x] Task: Add request/global token/sec metrics for smoke/eval artifacts.
  - Candidate owner: RCM smoke/eval layer, with core timestamps from materialization events.
  - Metrics:
    - end-to-end request tokens/sec including stalls;
    - decode tokens/sec excluding compression when feasible;
    - batch/global tokens/sec while materialization jobs are active.
  - Scenarios: 10.
- [x] Task: Document that CUDA free memory may not increase because vLLM preallocates KV pools.
  - Files: track docs and any user-facing smoke/eval README created for the feature.
  - Canonical memory-savings metric: reusable KV blocks/bytes, with CUDA snapshots as supplementary evidence.
  - Scenarios: 10.

## Phase 7: Verification

- [x] Task: Run fast vLLM static checks for touched core files.
  - Command template from `/home/rujikorn_sakana_ai/research/vllm-hyperkv`:
    - `git diff --check`
    - `ruff check vllm/v1/kv_layout vllm/v1/core/sched vllm/v1/worker tests/v1/kv_layout`
    - `.venv/bin/python -m compileall -q vllm/v1/kv_layout vllm/v1/core/sched vllm/v1/worker tests/v1/kv_layout`
- [x] Task: Run vLLM targeted tests.
  - Command template:
    - `.venv/bin/python -m pytest tests/v1/kv_layout -q --confcutdir=tests/v1/kv_layout` for local-safe tests.
    - Slurm/H100 for worker/scheduler tests that instantiate CUDA/vLLM runtime:
      `srun --partition=a3 --time=1-00:00:00 --gpus=1 /usr/bin/env PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m pytest tests/v1/kv_layout -q --confcutdir=tests/v1/kv_layout`
- [x] Task: Run RCM static checks/tests for plugin/eval files.
  - Command template from `/home/rujikorn_sakana_ai/research/reasoning-compression-machine`:
    - `uv run ruff check <touched RCM paths>` if project tooling supports it.
    - `uv run python -m compileall -q <touched RCM paths>`.
    - `uv run pytest <targeted RCM tests> -q`.
  - Use Slurm/H100 for GPU materializer/eval smoke tests.
- [x] Task: Run standalone HyperKV vLLM smoke under Slurm/H100.
  - Command to finalize after smoke script path is chosen.
  - Must include `PATH="$PWD/.venv/bin:$PATH"` for vLLM fork jobs so `ninja` is visible when needed.
  - Required evidence: at least one materialization commit, output text, memory snapshots, TPS metrics.
- [x] Task: Run tiny RCM eval smoke for Countdown/LinSys/AIME path after eval backend exists.
  - Command to finalize after backend CLI/config is implemented.
  - Required evidence: decoded artifacts and metrics JSON contain materialization metadata.

## Phase 8: Review, docs, and commits

- [x] Task: Update `plan.md` Change evidence after each meaningful implementation slice.
- [x] Task: Keep `resume.md` current after each work chunk and before context compaction.
- [x] Task: Update vLLM design docs if core API shape changes.
  - Candidate file: `docs/design/async_dynamic_kv_layout.md` or a new phase-2 design note if clearer.
- [x] Task: Update RCM `.lat-md/` docs if new plugin/eval modules are added.
  - Follow the `lat-md` skill before editing lattice docs.
- [x] Task: Run `codex-review` on the final spec, plan, resume, touched files, and Change evidence.
  - Review focus: core/plugin boundary, worker lifecycle safety, batch semantics, materializer writer safety, metrics, and tests mapping to scenarios.
- [x] Task: Fix straightforward review findings and rerun targeted verification.
- [x] Task: Commit in explicit-path, intent-split commits.
  - vLLM core commits separate from RCM plugin/eval commits.
  - Do not push unless Tan explicitly asks.
- [x] Task: Completion sync.
  - Mark track complete only after implementation, verification, review, docs sync, and commits are done.
  - Update `.conductor/tracks.md`, `metadata.json`, `resume.md`, and any relevant design docs.

## Notes / implementation assumptions

- The first worker executor may support one active materialization job per worker and queue additional jobs. This satisfies functional batch behavior without solving concurrent HyperKV compression scheduling in the first milestone.
- Worker background execution should avoid global CUDA synchronization in the decode loop. If PyTorch/CUDA stream/thread behavior forces worker-global stalls, record evidence and stop for design review before hiding the limitation.
- The RCM plugin registration function must be cheap and re-entrant. Heavy checkpoint loading belongs in the worker materializer, lazily on first use or explicit initialization.
- `live_text_position_mode="compressed"` must fail cleanly in phase 2. Do not silently map it to raw/original positions.
- For memory reporting, reusable KV bytes are more meaningful than CUDA free memory because vLLM preallocates KV cache blocks.
