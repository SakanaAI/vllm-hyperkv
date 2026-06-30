# Track Resume: Synchronous HyperKV Materialization for vLLM Generation

Track id: `synchronous-hyperkv-mate_20260630`

## Canonical docs

- Spec: [./spec.md](./spec.md)
- Plan: [./plan.md](./plan.md)
- Metadata: [./metadata.json](./metadata.json)
- Evidence (optional): [./evidence/](./evidence/)
- Phase-1 dependency: [../async-dynamic-kv-layout-_20260626/](../async-dynamic-kv-layout-_20260626/)

## Current state

Tan approved implementation on 2026-06-30 with the instruction to complete, test, verify, and record assumptions/findings. vLLM generic worker-materialization infrastructure is implemented, tested, and committed. RCM HyperKV plugin config/policy/checkpoint/materializer plus standalone smoke/metrics support are implemented, tested, documented in `.lat-md`, and committed. Slurm/H100 standalone smoke now passes after two vLLM runtime fixes that are implemented but not yet committed: async-scheduling output-token repair for dynamic-KV requests, and safe handling of raw logical blocks that start after a non-block-aligned materialized tail.

The feature scope is synchronous/barrier HyperKV materialization for vLLM generation/eval, not data generation. HyperKV remains out-of-tree as an RCM plugin. vLLM core owns generic worker materialization infrastructure, source leases, target reservations, worker transport, target-block writer safety, and layout commit/rollback.

## Active phase / task

- Phase: Phase 5 standalone vLLM smoke / Phase 6 eval backend.
- Task: commit the uncommitted vLLM smoke-runtime fixes, then add the RCM eval backend and run end-to-end eval smoke/regression checks.

## Last completed step

- Committed RCM smoke/metrics slice: `bcb690e2 feat(vllm): add hyperkv materialization smoke`.
- Slurm/H100 standalone vLLM HyperKV smoke passed with 4 materialization events and reusable-KV estimate of 4 blocks; artifacts under `tmp/vllm-hyperkv-smoke/qwen3-06b-source32/` in RCM.
- In progress: uncommitted vLLM fixes from the GPU smoke: `gpu_input_batch.py`, `gpu_model_runner.py`, `kv_layout/manager.py`, `kv_layout/state.py`, and tests.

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
  - Lint cleanup completed; commit: `0c7176d6a feat(kv): add worker materialization transport`.
- 2026-06-30: Implemented and committed the RCM HyperKV vLLM plugin package:
  - `src/ctx_to_lora/vllm_plugins/hyperkv/config.py`: strict policy/materializer argument parsing with support for `cache_logical_size={compressed,original}` and rejection of compressed live-text positions.
  - `src/ctx_to_lora/vllm_plugins/hyperkv/policy.py`: reasoning-aware block-aligned source-span policy that avoids prompt blocks and stops/holds back around reasoning markers.
  - `src/ctx_to_lora/vllm_plugins/hyperkv/checkpoint.py`: modulator-only checkpoint load plus target-model config proxy for ctx-encoder initialization.
  - `src/ctx_to_lora/vllm_plugins/hyperkv/materializer.py`: synchronous worker-local HyperKV materializer that computes source-token ctx features and writes only through vLLM's target writer.
  - `pyproject.toml`: `vllm.general_plugins` entry point `rcm_hyperkv`.
  - `.lat-md` docs updated for the new plugin boundary; tests added for config, policy, and materializer seams.
  - Commit: `76e55dcf feat(vllm): add hyperkv dynamic kv plugin`.
- 2026-06-30: Implemented and committed standalone RCM vLLM smoke/metrics slice:
  - `scripts/smoke/vllm_hyperkv_materialization.py` registers the plugin, forces V1 model runner via `VLLM_USE_V2_MODEL_RUNNER=0`, runs `LLM.generate` with `SamplingParams.extra_args["kv_memory"]`, writes `generated.jsonl`, `materialization_metrics.jsonl`, and `summary.json`, and supports `--min-tokens`/`--ignore-eos` to force smoke-length generation.
  - `HyperKVMaterializerConfig.metrics_jsonl_path` and materializer JSONL rows record source/target block counts, reusable-KV estimate, CUDA memory snapshots, latency, and source tokens/sec.
  - Commit: `bcb690e2 feat(vllm): add hyperkv materialization smoke`.
- 2026-06-30: Slurm/H100 smoke surfaced and validated two vLLM runtime fixes:
  - First failed because Qwen3 defaults to the vLLM V2 model runner; smoke now sets `VLLM_USE_V2_MODEL_RUNNER=0`.
  - Second failed because async scheduling left generated output IDs as `-1` placeholders when the worker materialization command arrived. `InputBatch` now tracks dynamic-KV request IDs and forces output-token tracking/repair for such requests; `GPUModelRunner._process_kv_materialization_commands(...)` repairs async output IDs before slicing materializer source tokens.
  - Third failed after a 16→1 token compression because the next raw logical block began after a non-block-aligned materialized tail. `DynamicKVRequestState.make_context(...)` now exposes only source-addressable raw blocks to policies, while retained layout accounting can keep non-source-addressable raw blocks for segment correctness. `_register_new_logical_blocks(...)` deliberately does not add source mappings while the visible cursor is not block-aligned.
  - Follow-up smoke with `source_chunk_tokens=32` passed: 2 prompts, 192 generated tokens, 4 materialization events, reusable-KV estimate 4 blocks, 22.44 tokens/s. Artifacts: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-smoke/qwen3-06b-source32/`.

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
- vLLM branch: `hyperkv/v0.22.0`, ahead of origin by 8 commits as of latest checkpoint.
- RCM repo root: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine`.
- RCM status at checkpoint: `TODO.md` dirty and user-owned; do not touch it unless Tan explicitly asks.
- Use Slurm/H100 for GPU runtime tests.
- Use `.venv/bin/python` in the vLLM fork unless the environment is deliberately changed; avoid plain `uv run` there because earlier editable vLLM setup triggered heavy CUDA compilation.
- Use `uv run` in RCM per its `AGENTS.md`.

## Where to pick up (next steps)

1. In vLLM, finish verification and commit the uncommitted runtime fixes:
   - Dirty pi-owned files: `.conductor/tracks/synchronous-hyperkv-mate_20260630/resume.md`, `tests/v1/kv_layout/test_manager.py`, `tests/v1/kv_layout/test_worker_contracts.py`, `vllm/v1/kv_layout/manager.py`, `vllm/v1/kv_layout/state.py`, `vllm/v1/worker/gpu_input_batch.py`, `vllm/v1/worker/gpu_model_runner.py`.
   - Re-run path-scoped `ruff check`, `ruff format --check`, `compileall`, targeted pytest, `git diff --check`, and `git diff --cached --check`.
   - Commit likely `fix(kv): repair dynamic kv smoke runtime` or split docs vs code if preferred. Do not push.
2. In RCM, keep `TODO.md` uncommitted/user-owned. Smoke/metrics code is already committed as `bcb690e2`.
3. Add the RCM eval backend/wiring for Countdown/LinSys/AIME-style generation artifacts with vLLM dynamic-KV metadata.
4. Run end-to-end eval smoke/regression checks and update plan/resume evidence.
5. Keep committing after meaningful slices; do not push unless Tan asks.

## Verification commands

Verification run for the vLLM generic materialization slice:

- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && .venv/bin/python -m compileall -q vllm/v1/kv_layout vllm/v1/core/sched/output.py vllm/v1/core/sched/scheduler.py vllm/v1/outputs.py vllm/v1/worker/kv_block_writer.py vllm/v1/worker/kv_materialization.py vllm/v1/worker/gpu_model_runner.py`
- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && .venv/bin/python -m pytest tests/v1/kv_layout/test_config.py tests/v1/kv_layout/test_manager.py tests/v1/kv_layout/test_registry.py tests/v1/kv_layout/test_kv_block_writer.py tests/v1/kv_layout/test_worker_materialization.py tests/v1/kv_layout/test_worker_contracts.py -q --confcutdir=tests/v1/kv_layout` — 31 passed.

Known local verification limitation:

- `tests/v1/kv_layout/test_scheduler_integration.py` currently fails before test logic in this environment with `RuntimeError: Failed to infer device type`; this needs Slurm/H100 or a CPU-enabled vLLM test setup. Full runtime verification remains pending.

RCM plugin verification already run before commit `76e55dcf`:

- `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run pytest tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py -q` — 9 passed.
- `ruff check src/ctx_to_lora/vllm_plugins tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed.
- `ruff format --check src/ctx_to_lora/vllm_plugins tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed.
- `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run python -m compileall -q src/ctx_to_lora/vllm_plugins tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed.
- `lat-md` checks via skill script for repo root, `src`, and `tests` — passed.

RCM smoke/metrics verification before commit `bcb690e2`:

- `ruff check src/ctx_to_lora/vllm_plugins scripts/smoke/vllm_hyperkv_materialization.py tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed.
- `ruff format --check src/ctx_to_lora/vllm_plugins scripts/smoke/vllm_hyperkv_materialization.py tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed after formatting the new smoke script.
- `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run python -m compileall -q src/ctx_to_lora/vllm_plugins scripts/smoke/vllm_hyperkv_materialization.py tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed.
- `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run pytest tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py -q` — 9 passed.
- `lat-md` check for `scripts/` — passed.

Latest vLLM verification for uncommitted runtime fixes:

- `ruff check vllm/v1/kv_layout/manager.py vllm/v1/kv_layout/state.py tests/v1/kv_layout/test_manager.py vllm/v1/worker/gpu_input_batch.py vllm/v1/worker/gpu_model_runner.py tests/v1/kv_layout/test_worker_contracts.py` — passed.
- `ruff format --check vllm/v1/kv_layout/manager.py vllm/v1/kv_layout/state.py tests/v1/kv_layout/test_manager.py vllm/v1/worker/gpu_input_batch.py vllm/v1/worker/gpu_model_runner.py tests/v1/kv_layout/test_worker_contracts.py` — passed.
- `.venv/bin/python -m compileall -q vllm/v1/kv_layout/manager.py vllm/v1/kv_layout/state.py vllm/v1/worker/gpu_input_batch.py vllm/v1/worker/gpu_model_runner.py tests/v1/kv_layout/test_manager.py tests/v1/kv_layout/test_worker_contracts.py` — passed.
- `.venv/bin/python -m pytest tests/v1/kv_layout/test_manager.py tests/v1/kv_layout/test_worker_contracts.py -q --confcutdir=tests/v1/kv_layout` — 14 passed.
- Broader targeted set passed: `.venv/bin/python -m pytest tests/v1/kv_layout/test_config.py tests/v1/kv_layout/test_manager.py tests/v1/kv_layout/test_registry.py tests/v1/kv_layout/test_kv_block_writer.py tests/v1/kv_layout/test_worker_materialization.py tests/v1/kv_layout/test_worker_contracts.py -q --confcutdir=tests/v1/kv_layout` — 33 passed.

Standalone Slurm/H100 smoke that passed:

```bash
cd /home/rujikorn_sakana_ai/research/reasoning-compression-machine
srun --partition=a3 --time=0-00:45:00 --gpus=1 --ntasks=1 --job-name=pi-hyperkv-smoke bash -lc '
  set -euo pipefail
  cd /home/rujikorn_sakana_ai/research/reasoning-compression-machine
  export PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src:${PYTHONPATH:-}
  export PATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv/.venv/bin:$PATH
  export VLLM_PLUGINS=rcm_hyperkv
  export VLLM_USE_V2_MODEL_RUNNER=0
  uv run python scripts/smoke/vllm_hyperkv_materialization.py \
    --model Qwen/Qwen3-0.6B \
    --checkpoint-path train_outputs/runs/20260609-135456_kGh1j8yc_10128/checkpoint-1/pytorch_model.bin \
    --output-dir tmp/vllm-hyperkv-smoke/qwen3-06b-source32 \
    --max-tokens 96 --min-tokens 64 --ignore-eos \
    --source-chunk-tokens 32 --raw-tail-tokens 0 \
    --max-model-len 2048 --gpu-memory-utilization 0.82 --enforce-eager
'
```

Result summary: `materialization_event_count=4`, `generated_token_count=192`, `materialization_reusable_kv_blocks_estimate=4`, `tokens_per_second=22.4367`. Artifacts under `tmp/vllm-hyperkv-smoke/qwen3-06b-source32/`.

## .lat-md drift checks

- Last run: not applicable for docs-only plan/spec update.
- Future RCM plugin/eval implementation should update `.lat-md/` docs if new modules or eval entrypoints are added.
