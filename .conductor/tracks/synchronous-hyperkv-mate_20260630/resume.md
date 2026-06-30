# Track Resume: Synchronous HyperKV Materialization for vLLM Generation

Track id: `synchronous-hyperkv-mate_20260630`

## Canonical docs

- Spec: [./spec.md](./spec.md)
- Plan: [./plan.md](./plan.md)
- Metadata: [./metadata.json](./metadata.json)
- Evidence (optional): [./evidence/](./evidence/)
- Phase-1 dependency: [../async-dynamic-kv-layout-_20260626/](../async-dynamic-kv-layout-_20260626/)

## Current state

Tan approved implementation on 2026-06-30 with the instruction to complete, test, verify, and record assumptions/findings. vLLM generic worker-materialization infrastructure is implemented and covered by targeted CPU-safe unit tests, but it is not committed yet and a lint cleanup is in progress. RCM HyperKV plugin/eval implementation is next after finishing lint, re-running targeted checks, and committing this vLLM slice.

The feature scope is synchronous/barrier HyperKV materialization for vLLM generation/eval, not data generation. HyperKV remains out-of-tree as an RCM plugin. vLLM core owns generic worker materialization infrastructure, source leases, target reservations, worker transport, target-block writer safety, and layout commit/rollback.

## Active phase / task

- Phase: Phase 4 RCM HyperKV plugin package.
- Task: implement RCM plugin config/policy/checkpoint/materializer, then add smoke/eval backend and run GPU verification.

## Last completed step

- Implemented and unit-tested the generic vLLM worker materialization path: contracts/registry, manager dispatch/result lifecycle, scheduler/model-runner transport, worker-local executor, target-block writer, and regression tests. Targeted unit tests passed, then lint found small cleanup items. One lint item was already fixed (`interfaces.py` removed quoted `torch.Tensor` annotations); remaining lint cleanup is the immediate resume task.

## Progress log

- 2026-06-30: Created track `synchronous-hyperkv-mate_20260630` for phase-2 synchronous HyperKV materialization.
- 2026-06-30: Drafted `spec.md` with generic worker-side materializer design, scheduler-to-worker command/result plumbing, safe target-block writer/view requirements, HyperKV plugin boundaries, reasoning-aware policy requirements, compressed-positioning options, eval scope, evidence plan, risks, and open design questions.
- 2026-06-30: Incorporated Tan-approved design answers and wrote `plan.md` for vLLM core + RCM plugin/eval implementation.
- 2026-06-30: Tan approved implementation and requested full completion/testing/regression verification.
- 2026-06-30: Began Phase 0 audit. Findings so far:
  - `ModelRunnerOutput` in `vllm/v1/outputs.py` is the natural worker-to-scheduler result carrier; it now carries `kv_materialization_results`.
  - `SchedulerOutput` in `vllm/v1/core/sched/output.py` is the natural scheduler-to-worker command carrier; it now carries `kv_materialization_commands`.
  - `EngineCore.step()` still calls `scheduler.update_from_output(...)` even when `total_num_scheduled_tokens == 0`, so no-forward materialization polling can flow through empty model-runner outputs.
  - `GPUModelRunner.execute_model(...)` now submits/polls materialization commands even when no tokens are scheduled and returns an empty output carrying materialization results when needed.
  - `CachedRequestState` in `vllm/v1/worker/gpu_input_batch.py` already stores `prompt_token_ids`, `output_token_ids`, and `get_token_id(idx)`, so worker materializers obtain source token IDs by slicing the logical source span from worker request state.
  - vLLM KV cache tensors are exposed through `GPUModelRunner.kv_caches`. The first writer supports unquantized 5D full-attention layouts `(2, blocks, block, heads, dim)` and `(blocks, 2, block, heads, dim)`, and rejects multi-group/packed/diff/quantized layouts with clean errors until explicitly supported.
  - RCM `CtxToKV.from_state_dict(...)` can instantiate the HyperKV modulator from `state_dict["modulator_sd"]` without constructing `ModulatedModel`; `CtxToKV._init_model(target_model)` then initializes the context encoder from a target-model config/dtype proxy. This avoids loading a second generation base model, but the HyperKV context encoder itself may still load model weights as required by the checkpoint.
- 2026-06-30: Implemented vLLM generic worker materialization core:
  - `vllm/v1/kv_layout/interfaces.py`: `KVMaterializationCommand`, `KVCacheGeometry`, `KVMaterializationContext`, `KVTargetBlockWriter`, `KVWorkerMaterializer`, memory/perf stats payloads.
  - `vllm/v1/kv_layout/registry.py`: worker-materializer registry.
  - `vllm/v1/kv_layout/manager.py`: pending worker command dispatch and worker result ingestion/commit/failure cleanup.
  - `vllm/v1/core/sched/output.py`, `vllm/v1/outputs.py`, `vllm/v1/core/sched/scheduler.py`: command/result transport.
  - `vllm/v1/worker/kv_block_writer.py`: constrained writer with shape/dtype/device/block validation and partial-block zeroing.
  - `vllm/v1/worker/kv_materialization.py`, `vllm/v1/worker/gpu_model_runner.py`: worker-local single-active-job executor and no-forward polling integration.
  - Tests added: `test_registry.py`, `test_kv_block_writer.py`, `test_worker_materialization.py`, plus manager coverage for worker command commit.
  - Verification before lint cleanup: compileall passed; targeted tests passed (`31 passed`).
  - Lint status: `ruff check ...` failed with import ordering in `vllm/v1/kv_layout/__init__.py`, a line-length issue and missing `Sequence` import/unused variable in `manager.py`. `interfaces.py` quoted-annotation warnings have already been fixed after the lint run.

## Accepted behaviors currently in scope

Approved scenarios in `spec.md`:

1. Worker materializer command reaches the owning worker.
2. Fake worker materializer proves transport and commit.
3. Bad target tensor shape fails safely.
4. Real HyperKV materializer compresses one block-aligned chunk.
5. Reasoning marker stops compression.
6. Per-request barrier does not globally stall independent requests.
7. Plugin cannot mutate core cache state directly.
8. Both HyperKV cache logical size modes are accepted while live text remains original.
9. Unsupported HyperKV checkpoint fails before cache mutation.
10. Eval smoke writes comparable artifacts with materialization metadata, VRAM/KV allocator snapshots, and token/sec metrics.

## Decisions / non-goals

- Data generation is out of scope.
- Same-request compression-generation overlap is out of scope.
- Global/whole-engine materialization barrier is out of scope.
- Compressed live-text positions are out of scope for implementation, but interfaces should not block a future compressed-timeline track.
- Hidden-state capture from vLLM base-model forward passes is out of scope. HyperKV computes ctx features from source token IDs using plugin-owned context encoder/modulator.
- Signal-collector hooks for H2O/SnapKV-like methods are design space only, not implementation scope.

## Deviations from approved spec/plan

- The first target-block writer intentionally supports only one unquantized full-attention KV cache group. This matches the initial supported runtime target and fails cleanly for multi-group/packed/quantized layouts. Broader layout support should be a follow-up only after a concrete model needs it.
- Scheduler-integration tests that instantiate a full CPU scheduler cannot run in the current CUDA-only build without device-detection setup; non-scheduler core/unit tests pass locally, and full runtime validation remains assigned to Slurm/H100.

## Blockers / risks

- Worker-local background materialization must avoid pretending to support batch progress if PyTorch/CUDA execution forces worker-global stalls. If implementation evidence shows unavoidable global stalls, stop for design review.
- Real HyperKV checkpoint compatibility may require auditing whether modulator/context-encoder loading can avoid a second full generation base model copy. Current audit suggests modulator-only load plus context-encoder initialization is feasible.
- KV target writer should initially reject unsupported packed/diff/quantized cache layouts with a clean error rather than writing incorrectly.

## Latest review outcome

- Status: no review run yet.
- Findings / fixes: none.

## Setup / prerequisites

- vLLM repo root: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`.
- vLLM branch: `hyperkv/v0.22.0`, ahead of origin by 7 commits as of checkpoint.
- RCM repo root: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine`.
- RCM status at checkpoint: `TODO.md` dirty and user-owned; do not touch it unless Tan explicitly asks.
- Use Slurm/H100 for GPU runtime tests.
- Use `.venv/bin/python` in the vLLM fork unless the environment is deliberately changed; avoid plain `uv run` there because earlier editable vLLM setup triggered heavy CUDA compilation.
- Use `uv run` in RCM per its `AGENTS.md`.

## Where to pick up (next steps)

1. Finish the vLLM lint cleanup:
   - run `ruff check ...` again;
   - likely fix import ordering in `vllm/v1/kv_layout/__init__.py` (use `ruff --fix` or manual ordering);
   - import `Sequence` in `vllm/v1/kv_layout/manager.py`, wrap the long `producer = ...` line, and remove the unused `failed_request_ids` local in `poll_materialization_results`.
2. Re-run compileall + targeted pytest, then `git diff --check` and `git diff --cached --check`.
3. Commit the vLLM generic materialization slice.
4. Implement the RCM HyperKV plugin under `src/ctx_to_lora/vllm_plugins/hyperkv/`:
   - strict config parsing;
   - reasoning-aware policy;
   - checkpoint/modulator loader;
   - synchronous materializer using vLLM target writer.
5. Add plugin tests and update RCM `.lat-md/` docs for the new plugin boundary.
6. Add standalone vLLM smoke and RCM eval backend, then run Slurm/H100 verification.
7. Keep committing after meaningful slices; do not push unless Tan asks.

## Verification commands

Verification run for the vLLM generic materialization slice:

- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && .venv/bin/python -m compileall -q vllm/v1/kv_layout vllm/v1/core/sched/output.py vllm/v1/core/sched/scheduler.py vllm/v1/outputs.py vllm/v1/worker/kv_block_writer.py vllm/v1/worker/kv_materialization.py vllm/v1/worker/gpu_model_runner.py`
- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && .venv/bin/python -m pytest tests/v1/kv_layout/test_config.py tests/v1/kv_layout/test_manager.py tests/v1/kv_layout/test_registry.py tests/v1/kv_layout/test_kv_block_writer.py tests/v1/kv_layout/test_worker_materialization.py tests/v1/kv_layout/test_worker_contracts.py -q --confcutdir=tests/v1/kv_layout` — 31 passed.

Known local verification limitation / current lint state:

- `tests/v1/kv_layout/test_scheduler_integration.py` currently fails before test logic in this environment with `RuntimeError: Failed to infer device type`; this needs Slurm/H100 or a CPU-enabled vLLM test setup. Full runtime verification remains pending.
- `ruff check ...` failed after the passing tests. Remaining cleanup should be small and is the immediate next step. The `interfaces.py` quoted-annotation lint warnings were fixed after the lint run; do not reintroduce them.

## .lat-md drift checks

- Last run: not applicable for docs-only plan/spec update.
- Future RCM plugin/eval implementation should update `.lat-md/` docs if new modules or eval entrypoints are added.
