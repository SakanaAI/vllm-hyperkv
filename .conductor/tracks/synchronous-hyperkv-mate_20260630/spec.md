# Track Spec: Synchronous HyperKV Materialization for vLLM Generation

Status: approved for implementation planning. The implementation plan in `plan.md` still requires explicit approval before coding starts.

## Context

This repository is a SakanaAI fork of `vllm-project/vllm` pinned to upstream tag `v0.22.0` on branch `hyperkv/v0.22.0`. The completed phase-1 track, `.conductor/tracks/async-dynamic-kv-layout-_20260626/`, added a generic dynamic KV layout framework under `vllm/v1/kv_layout/`.

Phase 1 provides these core contracts and mechanisms:

- `KVRetentionPlan`, `KVMaterializationIntent`, `KVMaterializationJob`, `KVMaterializationResult`, `KVVisibleSegment`, layout epochs, and materialization events in `vllm/v1/kv_layout/interfaces.py`.
- `KVLayoutRegistry.register_policy(...)` and `KVLayoutRegistry.register_producer(...)` in `vllm/v1/kv_layout/registry.py`.
- Core-owned source leases, target reservations, block-table replacement, rollback/failure cleanup, request-local backpressure, and transactional layout commits.
- Worker/model-runner support for compact physical KV slot positions while preserving logical transcript token lookup.
- Built-in raw-retention policies: `none`, `prompt_sliding_tail`, and `periodic_raw_truncation`.

The phase-1 producer protocol is enough for scheduler-side dummy lifecycle tests, but real HyperKV compression cannot be implemented cleanly with only `KVSegmentProducer.submit(...)` and `KVSegmentProducer.poll(...)`. HyperKV compression needs worker-side GPU state: request token state, model/cache tensors, target block memory, dtype/device/cache geometry, and HyperKV plugin state. Those resources live in worker/model-runner processes, not in the scheduler/control path.

This phase-2 track adds the missing generic worker-side materialization hook and uses HyperKV as the first plugin implementation. The first runtime milestone is synchronous/barrier for the affected request: compression may run in a worker-local background executor, but the request whose span is being compressed cannot decode until the materialization commits or fails. Other batch requests must remain functional and schedulable.

The design remains generic. Core vLLM owns cache safety and transport. Out-of-tree plugins own method-specific policy, checkpoint/config loading, and compression/materialization algorithms. HyperKV-specific names and checkpoint semantics must not leak into upstream-facing core abstractions.

## Goal

Enable vLLM generation/evaluation requests to use real HyperKV-style KV replacement with synchronous materialization:

1. A request generates normally through vLLM V1 decoder-only text generation.
2. A policy identifies a block-aligned generated-reasoning source span for compression.
3. Core creates a `KVMaterializationJob`, leases source raw blocks, and reserves invisible target blocks.
4. Core sends a generic worker materialization command to the worker owning the request.
5. A plugin-registered worker materializer obtains the source token IDs from worker request state, computes HyperKV context features locally with the HyperKV context encoder/modulator, and writes generated KV tensors into the reserved target blocks.
6. The worker returns a typed result.
7. Core commits the target blocks into the request's visible layout at a scheduler-safe boundary and retires the raw source blocks.
8. The request resumes generation.

The success state is a vLLM fork where Countdown/LinSys/AIME-style generation/evaluation can run through vLLM with HyperKV compression in barrier mode, without using the repo-owned HuggingFace/FlexAttention custom generation loop for the first smoke path.

## Non-goals

- Do not use this feature for reasoning data generation scripts in this track.
- Do not implement same-request compression-generation overlap in this track.
- Do not add a whole-engine/global materialization barrier.
- Do not allow plugins to mutate `KVCacheManager`, block pools, scheduler request maps, or worker block-table rows directly.
- Do not put HyperKV checkpoint/model logic into vLLM core.
- Do not capture vLLM base-model hidden states for HyperKV context features in this track.
- Do not support CPU fallback behavior.
- Do not support prefix caching, speculative decoding, pipeline parallelism, context parallelism, prompt logprobs, prompt embeddings, multimodal requests, or V2 runner for dynamic materialization requests.
- Do not implement compressed live-text/model-position timelines in this track. Design interfaces so compressed live-text positions can be added later.
- Do not implement H2O/SnapKV-style attention/saliency signal collection in this track. Reserve design space for a future `KVSignalCollector`-like hook if needed.
- Do not require a stable public upstream API for these experimental contracts yet.
- Do not push commits to remote branches unless explicitly requested.

## Approved design decisions

Tan approved these phase-2 decisions on 2026-06-30.

1. **Position mode for phase 2.** Implement `logical_original` live-text/model positions first. Future decode tokens keep original transcript/RoPE positions. Design the interfaces so a later `compressed_timeline` mode can supply explicit dynamic model positions, but do not implement compressed live-text positions in this track.
2. **HyperKV cache logical size.** Support both HyperKV generated-KV cache logical size modes, `compressed` and `original`, for materialized memory metadata and HyperKV target-position generation. Live generated text still uses original/logical positions.
3. **First HyperKV checkpoint family.** Target the blockwise causal-token generated-KV system first. Unsupported HyperKV variants fail fast.
4. **Source-span alignment.** Delay compression until a block-aligned source span is available. Do not silently round partial spans or write partial source blocks.
5. **Materializer placement.** Run materializers inside the existing vLLM worker/model-runner process through a worker-local executor and constrained core-owned context/writer APIs. Do not use a separate helper process in this track.
6. **Failure policy.** Fail fast on HyperKV materialization failure by default. Raw-layout fallback is out of scope unless explicitly configured in a future track.
7. **Eval proof path.** First prove the feature with a standalone vLLM smoke, then wire into the RCM eval path.
8. **Batch requests.** Batch requests must be functional. Barrier materialization blocks only the affected request. The first worker executor may run one active materialization job per worker and queue additional jobs; other requests should remain schedulable when resources allow.
9. **Global barrier.** Do not add a whole-engine/global barrier mode.
10. **Metrics.** Track VRAM/memory before and after compression, and token/sec speed metrics in addition to materialization latency and layout stats.
11. **Algorithm placement.** HyperKV lives as an out-of-tree RCM vLLM plugin, not inside core vLLM. Core vLLM contains only generic policy/materializer registries, scheduler/worker transport, and safe KV block writer infrastructure.

## Requirements

### Core/plugin ownership boundary

- Core vLLM must keep `KVMaterializationJob`, `KVMaterializationIntent`, `KVMaterializationResult`, `KVVisibleSegment`, and related layout contracts as shared core/fork contracts imported by plugins.
- Core vLLM must own allocation, source leases, target reservations, block-table rewrites, layout commit/rollback, worker transport, worker result validation, and cleanup.
- Plugins may register policies and worker materializers, inspect typed request/job/context metadata, and return typed decisions/results.
- Plugins must not directly mutate `KVCacheManager`, block pools, request block tables, scheduler state, or worker row state.
- HyperKV must integrate as an out-of-tree policy/materializer implementation through generic registration hooks.
- The dependency direction must be one-way: RCM plugin imports vLLM dynamic-KV contracts; core vLLM imports no RCM code.

### Easy add/remove algorithm model

- Core must expose generic registration for policy implementations and worker materializer implementations.
- Algorithms are selected by request config names, not by scheduler `if algorithm == ...` branches.
- Adding an algorithm should require a plugin package/module with a registration function, not edits to scheduler control flow.
- Removing an algorithm should mean uninstalling or disabling the plugin; stale configs should fail fast with unknown policy/materializer errors.
- Registration must be re-entrant because vLLM plugin loading can occur in multiple processes.
- Conflicting duplicate registrations must fail deterministically.

A representative plugin layout for RCM is:

```text
reasoning-compression-machine/
  src/ctx_to_lora/vllm_plugins/hyperkv/
    __init__.py          # vLLM plugin registration entrypoint
    config.py            # strict plugin config parsing/validation
    policy.py            # HyperKVReasoningPolicy
    materializer.py      # HyperKVSyncMaterializer
    checkpoint.py        # modulator/checkpoint loading + compatibility checks
    state.py             # per-request incremental HyperKV state
    metrics.py           # HyperKV-specific metadata helpers
```

A representative registration function is:

```python
def register() -> None:
    from vllm.v1.kv_layout.registry import KVLayoutRegistry

    KVLayoutRegistry.register_policy(
        "rcm_hyperkv_reasoning",
        make_hyperkv_reasoning_policy,
    )
    KVLayoutRegistry.register_worker_materializer(
        "rcm_hyperkv_sync",
        make_hyperkv_sync_materializer,
    )
```

### Worker-side materializer interface

- Add a generic worker-side materializer protocol, tentatively named `KVWorkerMaterializer`.
- Add a generic worker context, tentatively named `KVMaterializationContext`, that exposes only constrained materialization inputs:
  - request ID;
  - materialization job ID;
  - source logical span;
  - source token IDs for that span;
  - source physical block metadata when useful for validation;
  - target physical block metadata or a core-owned writer for reserved target blocks;
  - target token count;
  - cache geometry: layer count, KV head count, head dim, block size, cache group assumptions;
  - dtype and device;
  - model identity/config metadata required for compatibility checks;
  - plugin `producer_args` / materializer args;
  - position/cache logical size mode metadata;
  - per-job metrics helpers.
- The context must not expose allocator mutation methods.
- Worker materializer registration must be re-entrant and deterministic, similar to `KVLayoutRegistry.register_policy(...)`.
- The registry should keep current policy/control-side registration and add a worker-materializer registration path without making core names HyperKV-specific.

### Source token and context-feature contract

- Worker materializers obtain source token IDs from worker-side request state using the job's logical source span.
- vLLM already stores prompt and output token IDs in worker-side `CachedRequestState`; the materializer context should expose a validated source-token slice rather than requiring plugins to inspect internal request state directly.
- HyperKV materializers compute context features locally by running their registered context encoder/modulator inside the worker process.
- Phase 2 must not depend on capturing vLLM base-model hidden states. Hidden-state capture is a separate future design because it requires model-runner activation taps and extra memory retention.
- HyperKV chunk wrapping with prefix/suffix tokens remains plugin-owned and must be driven by explicit config/metadata.

### Scheduler-to-worker materialization transport

- A policy may emit a `KVMaterializationIntent` with `commit_mode="barrier"`.
- Core must validate the intent, lease source blocks, reserve target blocks, and create a `KVMaterializationJob` before any worker mutation begins.
- Scheduler output must carry materialization commands to the owning worker/model runner.
- Worker output must carry `KVMaterializationResult` objects, including failure errors, memory/speed metrics, and plugin metadata.
- The affected request must not schedule further decode tokens while its required barrier materialization job is pending.
- Other requests may continue scheduling when resources allow.
- A worker-local executor may run one active materialization job per worker and queue later jobs.

### KV-cache target writer/view contract

- Core/worker code must provide a safe way for a worker materializer to write generated KV tensors into reserved target blocks.
- The writer must validate:
  - number of layers;
  - KV head count;
  - head dimension;
  - block size;
  - target token count;
  - dtype;
  - device;
  - cache group count and supported cache layout;
  - final partial block behavior.
- The first implementation should support one full-attention KV cache group unless explicitly expanded.
- The writer should zero or otherwise mark unused final-block slots in a deterministic way for debugging and leak prevention.
- Target blocks must remain invisible to attention until core commits the layout.

### HyperKV plugin/materializer behavior

- The first HyperKV materializer should load only the HyperKV/modulator components needed to produce generated KV, not a second full base model copy, unless a compatibility proof shows that a second copy is unavoidable.
- The materializer must validate that the vLLM-loaded base model and HyperKV checkpoint are compatible before writing target blocks.
- The first supported HyperKV compression path is blockwise causal-token generated KV.
- Unsupported HyperKV variants must fail with clear errors before generation mutates cache layout.
- Compression operates on block-aligned source spans in the first implementation.
- The plugin must support both HyperKV generated-KV cache logical size modes, `compressed` and `original`, while keeping live generated text in original/logical positions.
- The plugin must reject compressed live-text position mode in this track with a clear error.
- The plugin must return metadata sufficient to audit source span, generated-KV count, compression latency, position/cache mode, checkpoint identity, and HyperKV-specific compression path.

### Reasoning-aware policy for eval/generation

- Add or support an out-of-tree policy that triggers HyperKV materialization for generated reasoning spans, not prompt spans.
- The policy must keep prompt KV raw and visible.
- The policy must stop requesting compression after the reasoning-end marker has been generated.
- The policy must retain a live generated tail according to explicit configuration.
- The policy must avoid compressing a trailing token prefix that could still become the reasoning-end marker.
- The policy must delay compression until the selected source span is block-aligned.
- The policy must record enough metadata for Countdown/LinSys/AIME result artifacts to explain each compression event.

### Position semantics

The phase-1 implementation supports compact physical KV slots while preserving logical/original model positions for generated tokens. Phase 2 keeps that live-text behavior.

Implemented in phase 2:

- `logical_original` live generated token positions.
- Full transcript token lookup for sampling/output/metrics.
- Compact physical KV slot positions for cache reads/writes.
- HyperKV materialized-memory metadata for both `cache_logical_size="compressed"` and `cache_logical_size="original"`.
- Clear rejection of compressed live-text position mode.

Designed for a later track, but not implemented here:

- a per-request compressed model-position timeline;
- explicit model position IDs for future scheduled decode tokens after each compression commit;
- worker/model-runner use of explicit dynamic position IDs instead of deriving positions from `num_computed_tokens`.

### Eval integration scope

- This track targets generation/evaluation, not data generation.
- The first user-facing proof is a standalone vLLM smoke script that proves HyperKV sync materialization on a tiny Countdown-like prompt.
- After the smoke passes, add an RCM eval backend that reuses existing Countdown/LinSys/AIME metric/artifact code while replacing the custom generation loop with vLLM generation.
- The final eval path must preserve existing answer-metric semantics and decoded output artifacts if it is meant to compare against current RCM eval results.

### Observability

For each materialization job, expose at least:

- job ID;
- request ID;
- policy name;
- materializer name;
- checkpoint/materializer identity;
- source logical span;
- source block count;
- target token count;
- target block count;
- trigger token index;
- commit token index;
- compression latency in milliseconds;
- barrier wait time in milliseconds;
- cache logical size mode;
- live-text position mode;
- status;
- actionable error on failure.

For memory/VRAM, expose both allocator-level and CUDA runtime snapshots:

- source blocks retired;
- target blocks reserved/committed;
- net KV blocks freed;
- estimated reusable KV bytes before/after compression;
- `torch.cuda.mem_get_info()` free/total before and after materialization;
- `torch.cuda.memory_allocated()` before/after;
- `torch.cuda.memory_reserved()` before/after;
- peak temporary memory during HyperKV compression when measurable.

For speed, expose:

- end-to-end request tokens/sec including barrier stalls;
- decode tokens/sec excluding compression where feasible;
- compression source tokens/sec;
- compression target KV tokens/sec;
- batch/global tokens/sec while materialization jobs are active;
- per-job latency and request barrier wait time.

For each request, expose at least:

- layout epoch;
- number of materialization commits;
- retained raw token count;
- materialized token count;
- evicted raw token count;
- current visible KV token count;
- configured live tail;
- whether reasoning-end marker stopped further compression.

## Acceptance criteria

- Default vLLM requests and phase-1 raw-retention policies remain unchanged.
- Dynamic materialization requests still fail fast for unsupported feature combinations.
- Plugins can register generic worker materializers without HyperKV-specific core names.
- Algorithms can be added/removed through plugin registration and request config, with no scheduler branches for specific algorithms.
- A scheduler-created materialization job reaches the owning worker as a command with reserved target blocks and leased source blocks.
- The affected request stalls in barrier mode while the worker materializer runs.
- Other batch requests remain schedulable during per-request barrier materialization when resources allow.
- A worker materializer can write generated KV tensors into reserved target blocks through a constrained writer/view and cannot mutate allocation state directly.
- Successful worker materialization results commit transactionally: target blocks become visible only after scheduler commit, and source blocks are retired only after commit.
- Failed worker materialization results release target blocks/source leases and fail the request by default.
- Stale worker results cannot commit after request abort, finish, preemption/reset, or incompatible layout epoch change.
- HyperKV plugin/materializer validates model/checkpoint/cache compatibility before writing KV.
- HyperKV plugin/materializer obtains source token IDs from vLLM worker request state and computes context features with the plugin-owned context encoder/modulator, not by capturing vLLM hidden states.
- The first HyperKV generation smoke test produces output after at least one real compression/materialization commit.
- Countdown/LinSys/AIME eval integration is not considered complete until decoded output artifacts and metrics can be produced through the existing eval semantics or an explicitly approved replacement artifact contract.
- Metrics include materialization latency, VRAM/KV allocator before/after snapshots, and token/sec speed metrics.
- Compressed live-text positioning is rejected clearly while the interfaces remain extensible enough for a later compressed-timeline track.

## Expected behaviors

### Synchronous materialization happy path

A request reaches a configured generated-reasoning compression boundary. The policy emits a barrier materialization intent. Core leases the selected raw source blocks, reserves target blocks, sends a worker command, and blocks only the affected request. The worker materializer slices source token IDs from request state, runs HyperKV compression in the worker process, writes HyperKV-generated KV into target blocks, and returns success. Core commits the new layout, frees retired source blocks, increments the layout epoch, records metrics, and the request resumes decoding.

### HyperKV plugin loading

An out-of-tree RCM package registers a policy and worker materializer through vLLM plugin loading. Requests selecting that policy fail if the plugin is not registered. Duplicate registration of the same object is idempotent; conflicting duplicate registration fails deterministically. Removing or disabling the plugin makes stale configs fail fast with unknown policy/materializer errors.

### Worker writer safety

A materializer attempts to write tensors with the wrong layer count, KV head count, head dimension, dtype, device, or target token count. The writer rejects the write before any layout commit. Core releases resources, fails the request by default, and reports an actionable materialization error. No target block becomes visible.

### Reasoning-end stop condition

A request generates the configured reasoning-end marker. The policy records that the reasoning phase has ended and stops emitting future compression intents. Answer tokens generated after the marker remain raw/live for the rest of the request.

### Source span alignment

A compression boundary occurs at a token index that is not aligned to `block_size`. The policy delays compression until a block-aligned source span is available. It must not silently compress a partial block through an unsupported writer path.

### Batch request behavior

Two or more requests are active. Request A reaches a HyperKV compression boundary and enters barrier state. Request B remains schedulable. The worker-local materialization executor may run one active job and queue later jobs, but scheduler state must not impose a global barrier.

### Cache logical size modes

A HyperKV request selects `cache_logical_size="compressed"` or `cache_logical_size="original"`. The materializer uses the selected mode to produce target generated-KV position metadata and output tensors. Live generated text remains in original/logical positions in both modes.

### Compressed live-text positioning is rejected

A request asks for compressed live-text/model positions. Validation rejects it with a clear error explaining that phase 2 supports original live-text positions only and that compressed timelines are reserved for a later track.

### Failure safety

A HyperKV materializer fails after target blocks are reserved. The worker returns a failed result, or core converts an exception into a failed result. Core releases target blocks and source leases, fails the request by default, and emits error metrics. No partially written target block becomes visible to attention.

## Scenario examples

### Scenario 1: Worker materializer command reaches the owning worker

A dynamic request emits a barrier materialization intent for source span `[2048:2560)`. Core creates a `KVMaterializationJob`, reserves target blocks, and includes a worker materialization command in scheduler output. The worker receives the command before any further decode work for that request.

### Scenario 2: Fake worker materializer proves transport and commit

A test-only worker materializer writes deterministic KV data into target blocks and reports success. Core commits the target blocks into the visible layout, retires the source blocks, and the next decode step uses the compacted physical block row.

### Scenario 3: Bad target tensor shape fails safely

A worker materializer returns/generated tensors with a wrong head dimension. The KV writer rejects the write. The request fails by default. Target blocks are released and never become visible.

### Scenario 4: Real HyperKV materializer compresses one block-aligned chunk

A HyperKV plugin loads compatible modulator weights and compresses one generated-reasoning chunk. The worker writes generated KV into reserved target blocks. Core commits the materialized segment, and generation continues for at least one token after the commit.

### Scenario 5: Reasoning marker stops compression

A Countdown/AIME-style prompt generates reasoning tokens, then emits the reasoning-end marker. Compression events may occur before the marker. After the marker, the policy emits no more materialization intents, and answer generation proceeds without further HyperKV replacement.

### Scenario 6: Per-request barrier does not globally stall independent requests

Two requests are active. Request A hits a HyperKV compression boundary and blocks while the worker materializer runs. Request B remains schedulable and can decode if the scheduler has resources. Request A resumes after commit.

### Scenario 7: Plugin cannot mutate core cache state directly

A HyperKV worker materializer receives a constrained context and writer. It can read allowed source token/metadata and write reserved target blocks, but it cannot allocate/free blocks or rewrite block-table rows. Core owns the commit.

### Scenario 8: Both HyperKV cache logical size modes are accepted

Two otherwise identical smoke requests run with `cache_logical_size="compressed"` and `cache_logical_size="original"`. Both use original live-text positions. Each run records the selected cache logical size in materialization metadata and reaches at least one successful materialization commit.

### Scenario 9: Unsupported HyperKV checkpoint fails before cache mutation

A request selects a HyperKV materializer whose checkpoint uses an unsupported causal-token generator variant or incompatible base-model geometry. Validation fails before target writes. The error names the unsupported checkpoint/config field.

### Scenario 10: Eval smoke writes comparable artifacts

A tiny Countdown/LinSys/AIME-style eval run uses vLLM generation with at least one HyperKV compression commit and writes decoded outputs plus metrics through the approved eval artifact path. The artifact records materialization metadata, VRAM/KV allocator snapshots, and token/sec metrics for audit.

## Evidence plan (scenario → proof)

- Scenario 1: Worker materializer command reaches the owning worker
  - Proof: scheduler/model-runner integration test using a fake registered materializer; assert command routing, request-local barrier state, source leases, and target reservation metadata.

- Scenario 2: Fake worker materializer proves transport and commit
  - Proof: worker-level test or Slurm GPU smoke that writes deterministic target KV and verifies layout epoch, visible blocks, and next-step block-table row replacement.

- Scenario 3: Bad target tensor shape fails safely
  - Proof: unit tests for the KV target writer/view with wrong layer/head/head_dim/dtype/device/length cases and cleanup assertions.

- Scenario 4: Real HyperKV materializer compresses one block-aligned chunk
  - Proof: H100 smoke under Slurm with a tiny compatible checkpoint or fixture checkpoint; assert at least one successful materialization event and post-commit generation.

- Scenario 5: Reasoning marker stops compression
  - Proof: policy unit tests with synthetic token sequences containing complete marker, partial trailing marker prefix, and post-marker answer tokens.

- Scenario 6: Per-request barrier does not globally stall independent requests
  - Proof: scheduler test with two requests and a slow fake worker materializer; assert only the affected request is skipped and another request remains schedulable.

- Scenario 7: Plugin cannot mutate core cache state directly
  - Proof: protocol/type inspection and runtime test showing materializer receives no allocator/block-table mutation APIs; registry test for worker materializer registration.

- Scenario 8: Both HyperKV cache logical size modes are accepted
  - Proof: plugin policy/materializer tests or H100 smoke variants for `compressed` and `original` cache logical sizes, with original live-text position mode asserted.

- Scenario 9: Unsupported HyperKV checkpoint fails before cache mutation
  - Proof: plugin validation tests with incompatible config fixtures; assert no target writes are attempted and any reserved resources are cleaned up.

- Scenario 10: Eval smoke writes comparable artifacts
  - Proof: Slurm/H100 smoke command that runs one tiny eval sample and checks decoded text, metrics JSON, materialization-event metadata, VRAM snapshots, and token/sec fields exist.

## Constraints / assumptions

- Runtime support remains CUDA-only.
- The first target is vLLM V1 GPU runner, decoder-only text generation, full-attention KV cache, one uniform block size.
- Prefix caching, speculative decoding, pipeline parallelism, context parallelism, prompt logprobs, prompt embeddings, multimodal prompts, and V2 runner remain unsupported for dynamic materialization requests.
- The first materialization source spans are block-aligned.
- HyperKV plugin code lives outside this repository, expected under `src/ctx_to_lora/vllm_plugins/hyperkv/` in `/home/rujikorn_sakana_ai/research/reasoning-compression-machine`.
- The first implementation may use `vllm.general_plugins`; the design should remain compatible with a future dedicated `vllm.kv_memory_plugins` entry point group.
- Barrier materialization is request-local by default.
- Data-generation scripts are out of scope for this track.
- Exact token parity with the existing RCM custom generation loop is not guaranteed until sampling, block alignment, and checkpoint compatibility are explicitly matched.

## Risks

- **Worker ownership risk:** worker-side materialization crosses scheduler/worker boundaries and can easily create stale commands or commit results to the wrong request/epoch if IDs and epochs are not validated everywhere.
- **KV tensor layout risk:** writing generated KV into vLLM cache blocks requires exact shape/layout/dtype/device agreement. A silent mismatch would produce incorrect attention without obvious crashes.
- **Position semantics risk:** even with original live-text positions, generated-KV cache logical size metadata must match HyperKV training/eval semantics. Compressed live-text positioning is deferred because it requires a third timeline.
- **Plugin safety risk:** exposing too much worker state to plugins can recreate the unsafe direct-mutation API the core abstraction is meant to prevent.
- **Checkpoint compatibility risk:** HyperKV checkpoints may assume HF/FlexAttention runtime details that are not identical to vLLM model-runner internals.
- **Performance risk:** synchronous compression pauses the affected request and may reduce throughput. Batch requests remain functional, but GPU contention can still reduce global tokens/sec.
- **Eval comparability risk:** block alignment and position-mode choices may make vLLM sync HyperKV outputs differ from the existing RCM custom loop. Differences must be documented rather than hidden.
- **Memory measurement risk:** CUDA free memory may not rise after compression because vLLM preallocates KV blocks. The reusable KV-block byte estimate is the canonical memory-savings metric; CUDA memory snapshots are supplementary.

## Open questions

No implementation-blocking design questions remain after the approved decisions above. If implementation discovers that a second base-model copy is unavoidable for HyperKV, stop and update this spec before proceeding.
