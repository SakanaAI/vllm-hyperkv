# Track Resume: Synchronous HyperKV Materialization for vLLM Generation

Track id: `synchronous-hyperkv-mate_20260630`

## Canonical docs

- Spec: [./spec.md](./spec.md)
- Plan: [./plan.md](./plan.md)
- Metadata: [./metadata.json](./metadata.json)
- Evidence (optional): [./evidence/](./evidence/)
- Phase-1 dependency: [../async-dynamic-kv-layout-_20260626/](../async-dynamic-kv-layout-_20260626/)

## Current state

Tan approved implementation on 2026-06-30 with the instruction to complete, test, verify, and record assumptions/findings. Phase 2 is implemented, reviewed, verified, documented, and locally committed. vLLM generic worker-materialization infrastructure is committed as `0c7176d6a`, runtime smoke fixes are committed as `d89e0b9f1`, Conductor eval evidence is committed as `49641edcb`, and post-review typed-failure/memory-snapshot hardening is committed as `16a2b9d4d`. RCM HyperKV plugin, standalone smoke, eval backend, policy fixes, and post-review validation hardening are committed as `76e55dcf`, `bcb690e2`, `4a065213`, `cdb72837`, and `a995d79d`. Slurm/H100 standalone smoke, eval smoke, post-review eval smoke, and scheduler integration tests pass. RCM `TODO.md` remains dirty/user-owned and must not be staged.

The feature scope is synchronous/barrier HyperKV materialization for vLLM generation/eval, not data generation. HyperKV remains out-of-tree as an RCM plugin. vLLM core owns generic worker materialization infrastructure, source leases, target reservations, worker transport, target-block writer safety, and layout commit/rollback.

## Active phase / task

- Phase: Complete.
- Task: no active implementation task remains. Do not push unless Tan explicitly asks.

## Last completed step

- Fixed all actionable Codex review findings and committed them in RCM (`a995d79d`) and vLLM (`16a2b9d4d`).
- Post-review Slurm/H100 RCM eval smoke passed through `scripts/run_eval.py generation_backend=vllm_dynamic_kv` on a tiny Countdown canonical parquet shard.
- Output dir: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-eval-smoke/qwen3-06b-countdown-reviewfix-20260630-112752/`.
- Smoke summary: 2 generated rows, 192 generated tokens, 4 materialization events, reusable-KV estimate 4 blocks, 128 source tokens materialized, 4 target tokens, 18.7746 tokens/s. Each generated row has `generation_backend="vllm_dynamic_kv"`, `vllm_generated_token_count=96`, `vllm_hyperkv_materialization_events=2`, and `vllm_hyperkv_reusable_kv_blocks_estimate=2`. Materialization metrics now include CUDA allocated/reserved/free/total memory fields.
- Slurm/H100 scheduler integration verification passed: `tests/v1/kv_layout/test_scheduler_integration.py` — 4 passed.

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
  - Commit: `d89e0b9f1 fix(kv): repair dynamic kv smoke runtime`.
- 2026-06-30: Implemented and locally verified the RCM vLLM dynamic-KV eval backend:
  - `EvalConfig.generation_backend` now accepts `"hf"` (default) or `"vllm_dynamic_kv"`; vLLM-only fields include dtype, max model length, tensor parallel size, GPU memory utilization, min tokens, ignore EOS, max seqs/batched tokens, HyperKV source chunk size, raw tail, cache logical size, incremental mode, stop-after-reasoning-end, target token count, and require-materialization flag.
  - `src/ctx_to_lora/eval/runner.py` dispatches `generation_backend="vllm_dynamic_kv"` to the new backend before loading the HF/packed model path.
  - `src/ctx_to_lora/eval/vllm_dynamic_kv_eval.py` tokenizes eval datasets with the same RCM data contracts, calls `vllm.LLM.generate()` with exact `prompt_token_ids` and `SamplingParams.extra_args["kv_memory"]`, reads plugin materialization JSONL, groups worker-internal materializer request ids back to public vLLM request ids, and writes standard generated-text JSONL rows plus top-level `vllm_*` / `vllm_hyperkv_*` metadata so existing Countdown/LinSys/AIME metrics still run through `generation_eval.py`.
  - Eval backend sets `VLLM_WORKER_MULTIPROC_METHOD=spawn` before importing vLLM because `run_eval` touches CUDA backend state before backend dispatch and vLLM's default forked engine cannot safely inherit that state.
  - `tests/test_vllm_dynamic_kv_eval.py` covers artifact decoding, worker-internal request id grouping, empty checkpoint dataset validation, and policy payload construction with fakes; `tests/test_generation_eval_batch_size_defaults.py` covers EvalConfig validation for the new backend.
- 2026-06-30: Fixed an RCM HyperKV policy issue found by eval smoke:
  - Countdown-style eval prompts can contain legacy/teacher reasoning in context, including Qwen reasoning-end markers. `HyperKVReasoningPolicy` now only lets markers generated by the current request stop generated-reasoning compression; prompt/context markers no longer disable materialization for the whole request.
  - Added `tests/test_vllm_hyperkv_policy.py::test_policy_ignores_reasoning_marker_inside_prompt`.
- 2026-06-30: Slurm/H100 RCM eval smoke passed:
  - Command used `scripts/run_eval.py` with `generation_backend=vllm_dynamic_kv`, local vLLM fork on `PYTHONPATH`, `VLLM_PLUGINS=rcm_hyperkv`, `VLLM_USE_V2_MODEL_RUNNER=0`, checkpoint `train_outputs/runs/20260609-135456_kGh1j8yc_10128/checkpoint-1/pytorch_model.bin`, dataset `countdown_3to4_qwen3_06b/worker_00/val-00000.parquet`, `max_val_samples_per_ds=2`, `max_new_tokens=96`, `vllm_min_tokens=64`, `vllm_ignore_eos=true`, `vllm_hyperkv_source_chunk_tokens=32`, `vllm_hyperkv_raw_tail_tokens=0`, `vllm_hyperkv_stop_after_reasoning_end=false`, `vllm_max_model_len=2048`, `vllm_enforce_eager=true`.
  - Output dir: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-eval-smoke/qwen3-06b-countdown-20260630-105353/`.
  - Evidence: materialization JSONL has 4 rows; generated-text JSONL has 2 rows with 2 materialization events and reusable-KV estimate 2 per row; result JSON reports 4 events, reusable-KV estimate 4, 192 generated tokens, and 18.0833 tokens/s.
- 2026-06-30: Ran final Codex review and fixed all actionable findings:
  - High: worker-side materialization setup failures could escape before becoming typed scheduler-ingestible results. Fixed in `16a2b9d4d fix(kv): return typed materialization setup failures`; tests now cover source-token and writer setup failures returning failed `KVMaterializationResult` without target mutation.
  - High: RCM HyperKV materializer ignored vLLM-loaded model identity. Fixed in `a995d79d fix(vllm): harden hyperkv materialization validation`; the materializer now validates loaded model vs checkpoint/target identity before loading/writing.
  - Medium: sync plugin exposed `commit_mode="overlap"`. Fixed in `a995d79d`; only `barrier` is accepted.
  - Medium: `source_chunk_tokens` was silently rounded to block size. Fixed in `a995d79d`; non-block-multiple settings fail clearly.
  - Minor: memory snapshots lacked CUDA free/total. Fixed in both repos; vLLM result snapshots and RCM JSONL metrics now include free/total bytes.
  - Verification gap: scheduler integration tests were rerun under Slurm/H100 and passed (`4 passed`).
- 2026-06-30: Post-review RCM eval smoke passed:
  - Output dir: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-eval-smoke/qwen3-06b-countdown-reviewfix-20260630-112752/`.
  - Evidence: materialization JSONL has 4 rows; generated-text JSONL has 2 rows with 2 materialization events and reusable-KV estimate 2 per row; result JSON reports 4 events, reusable-KV estimate 4, 192 generated tokens, and 18.7746 tokens/s; materialization memory snapshots include `cuda_memory_allocated_bytes`, `cuda_memory_reserved_bytes`, `cuda_memory_free_bytes`, `cuda_memory_total_bytes`, and `device`.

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
- Scheduler-integration tests still fail locally before test logic in the CUDA-only environment with `RuntimeError: Failed to infer device type`; the same test file passes under Slurm/H100 and is the canonical verification for that slice.

## Blockers / risks

- No active implementation blocker remains for phase 2.
- Worker-local HyperKV materialization is synchronous/barrier for the affected request and materially increases per-request latency during materialization. This is expected for phase 2; overlap/concurrency optimization is a future track.
- KV target writer still intentionally rejects unsupported packed/diff/quantized/multi-group cache layouts with a clean error rather than writing incorrectly.

## Latest review outcome

- Status: Codex review completed; all actionable high/medium findings were fixed and committed.
- Fixed findings: typed setup-failure results (`16a2b9d4d`), model/checkpoint identity validation (`a995d79d`), sync-only barrier config (`a995d79d`), explicit block-multiple source chunk validation (`a995d79d`), CUDA free/total memory snapshots (`16a2b9d4d`, `a995d79d`), and Slurm/H100 scheduler integration verification (`4 passed`).
- A second narrow Codex review rerun was attempted after the fixes but timed out without returning findings; targeted verification and post-review Slurm eval smoke passed.

## Setup / prerequisites

- vLLM repo root: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`.
- vLLM branch: `hyperkv/v0.22.0`, ahead of origin by 11 commits before the final completion-doc commit.
- RCM repo root: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine`.
- RCM status now: branch `main` ahead of origin by 31; worktree dirty only because `TODO.md` is modified/user-owned. Do not touch or stage `TODO.md` unless Tan explicitly asks.
- Use Slurm/H100 for GPU runtime tests.
- Use `.venv/bin/python` in the vLLM fork unless the environment is deliberately changed; avoid plain `uv run` there because earlier editable vLLM setup triggered heavy CUDA compilation.
- Use `uv run` in RCM per its `AGENTS.md`.

## Where to pick up (next steps)

1. No implementation work remains.
2. Keep RCM `TODO.md` uncommitted/user-owned. Do not stage runtime artifacts under `tmp/`.
3. Do not push unless Tan asks.

## Verification commands

Verification run for the vLLM generic materialization slice:

- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && .venv/bin/python -m compileall -q vllm/v1/kv_layout vllm/v1/core/sched/output.py vllm/v1/core/sched/scheduler.py vllm/v1/outputs.py vllm/v1/worker/kv_block_writer.py vllm/v1/worker/kv_materialization.py vllm/v1/worker/gpu_model_runner.py`
- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && .venv/bin/python -m pytest tests/v1/kv_layout/test_config.py tests/v1/kv_layout/test_manager.py tests/v1/kv_layout/test_registry.py tests/v1/kv_layout/test_kv_block_writer.py tests/v1/kv_layout/test_worker_materialization.py tests/v1/kv_layout/test_worker_contracts.py -q --confcutdir=tests/v1/kv_layout` — 31 passed.

Known local verification limitation:

- `tests/v1/kv_layout/test_scheduler_integration.py` fails before test logic on the login/CPU environment with `RuntimeError: Failed to infer device type`; it passed under Slurm/H100 and should be treated as GPU-only verification in this CUDA-only project.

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

vLLM verification for committed runtime fixes (`d89e0b9f1`):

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

Latest RCM vLLM dynamic-KV eval slice verification:

- `uv run ruff check src/ctx_to_lora/eval/vllm_dynamic_kv_eval.py src/ctx_to_lora/eval/runner.py src/ctx_to_lora/configs/hydra.py src/ctx_to_lora/vllm_plugins/hyperkv/policy.py tests/test_vllm_dynamic_kv_eval.py tests/test_generation_eval_batch_size_defaults.py tests/test_vllm_hyperkv_policy.py` — passed.
- `uv run ruff format --check src/ctx_to_lora/eval/vllm_dynamic_kv_eval.py src/ctx_to_lora/eval/runner.py src/ctx_to_lora/configs/hydra.py src/ctx_to_lora/vllm_plugins/hyperkv/policy.py tests/test_vllm_dynamic_kv_eval.py tests/test_generation_eval_batch_size_defaults.py tests/test_vllm_hyperkv_policy.py` — passed.
- `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run python -m compileall -q src/ctx_to_lora/eval/vllm_dynamic_kv_eval.py src/ctx_to_lora/eval/runner.py src/ctx_to_lora/configs/hydra.py src/ctx_to_lora/vllm_plugins/hyperkv/policy.py tests/test_vllm_dynamic_kv_eval.py tests/test_generation_eval_batch_size_defaults.py tests/test_vllm_hyperkv_policy.py` — passed.
- `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run pytest tests/test_vllm_dynamic_kv_eval.py tests/test_generation_eval_batch_size_defaults.py tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py -q` — 23 passed.
- `lat-md` checks for RCM `src` and `tests` — passed.
- Slurm/H100 eval smoke through `scripts/run_eval.py generation_backend=vllm_dynamic_kv` passed; artifact dir: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-eval-smoke/qwen3-06b-countdown-20260630-105353/`.

Post-review verification:

- vLLM: `ruff check vllm/v1/kv_layout vllm/v1/worker/kv_materialization.py tests/v1/kv_layout` — passed.
- vLLM: `ruff format --check vllm/v1/worker/kv_materialization.py vllm/v1/kv_layout/interfaces.py tests/v1/kv_layout/test_worker_materialization.py` — passed.
- vLLM: `.venv/bin/python -m compileall -q vllm/v1/kv_layout vllm/v1/worker/kv_materialization.py tests/v1/kv_layout` — passed.
- vLLM local-safe tests: `.venv/bin/python -m pytest tests/v1/kv_layout -q --confcutdir=tests/v1/kv_layout --ignore=tests/v1/kv_layout/test_scheduler_integration.py` — 49 passed.
- vLLM Slurm/H100 scheduler tests: `srun --partition=a3 --time=0-00:30:00 --gpus=1 --ntasks=1 --job-name=pi-kv-sched-test /usr/bin/env PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m pytest tests/v1/kv_layout/test_scheduler_integration.py -q --confcutdir=tests/v1/kv_layout` — 4 passed.
- RCM: `uv run ruff check src/ctx_to_lora/vllm_plugins/hyperkv/config.py src/ctx_to_lora/vllm_plugins/hyperkv/policy.py src/ctx_to_lora/vllm_plugins/hyperkv/checkpoint.py src/ctx_to_lora/vllm_plugins/hyperkv/materializer.py tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed.
- RCM: `uv run ruff format --check src/ctx_to_lora/vllm_plugins/hyperkv/config.py src/ctx_to_lora/vllm_plugins/hyperkv/policy.py src/ctx_to_lora/vllm_plugins/hyperkv/checkpoint.py src/ctx_to_lora/vllm_plugins/hyperkv/materializer.py tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed.
- RCM: `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run python -m compileall -q src/ctx_to_lora/vllm_plugins/hyperkv/config.py src/ctx_to_lora/vllm_plugins/hyperkv/policy.py src/ctx_to_lora/vllm_plugins/hyperkv/checkpoint.py src/ctx_to_lora/vllm_plugins/hyperkv/materializer.py tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py` — passed.
- RCM plugin tests: `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run pytest tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py -q` — 13 passed.
- RCM eval+plugin tests: `PYTHONPATH=/home/rujikorn_sakana_ai/research/vllm-hyperkv:$PWD/src uv run pytest tests/test_vllm_dynamic_kv_eval.py tests/test_generation_eval_batch_size_defaults.py tests/test_vllm_hyperkv_plugin_config.py tests/test_vllm_hyperkv_policy.py tests/test_vllm_hyperkv_materializer.py -q` — 26 passed.
- RCM post-review Slurm/H100 eval smoke passed; artifact dir: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine/tmp/vllm-hyperkv-eval-smoke/qwen3-06b-countdown-reviewfix-20260630-112752/`.

## .lat-md drift checks

- Last run: `lat-md` checks for RCM `src` and `tests` after adding the eval backend docs passed.
- Future changes should update `.lat-md/` docs if the eval backend entrypoint, artifact schema, or config selector changes.
