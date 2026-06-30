# Track Spec: Synchronous HyperKV Materialization for vLLM Generation

Status: draft pending design approval.

## Context

This repository is a SakanaAI fork of `vllm-project/vllm` pinned to upstream tag `v0.22.0` on branch `hyperkv/v0.22.0`. The completed phase-1 track, `.conductor/tracks/async-dynamic-kv-layout-_20260626/`, added a generic dynamic KV layout framework under `vllm/v1/kv_layout/`.

Phase 1 provides these core contracts and mechanisms:

- `KVRetentionPlan`, `KVMaterializationIntent`, `KVMaterializationJob`, `KVMaterializationResult`, `KVVisibleSegment`, layout epochs, and materialization events in `vllm/v1/kv_layout/interfaces.py`.
- `KVLayoutRegistry.register_policy(...)` and `KVLayoutRegistry.register_producer(...)` in `vllm/v1/kv_layout/registry.py`.
- Core-owned source leases, target reservations, block-table replacement, rollback/failure cleanup, request-local backpressure, and transactional layout commits.
- Worker/model-runner support for compact physical KV slot positions while preserving logical transcript token lookup.
- Built-in raw-retention policies: `none`, `prompt_sliding_tail`, and `periodic_raw_truncation`.

The phase-1 producer protocol is enough for scheduler-side dummy lifecycle tests, but real HyperKV compression cannot be implemented cleanly with only `KVSegmentProducer.submit(...)` and `KVSegmentProducer.poll(...)`. HyperKV compression needs worker-side GPU state: model/cache tensors, target block memory, dtype/device/cache geometry, and HyperKV plugin state. Those resources live in worker/model-runner processes, not in the scheduler/control path.

This phase-2 track adds the missing generic worker-side materialization hook and uses HyperKV as the first plugin implementation. The goal is synchronous/barrier generation first: compression may take time, and the affected request pauses while compression runs. Compression-generation overlap remains a later phase.

The design remains generic. Core vLLM owns cache safety and transport. Out-of-tree plugins own method-specific policy, checkpoint/config loading, and compression/materialization algorithms. HyperKV-specific names and checkpoint semantics must not leak into upstream-facing core abstractions.

## Goal

Enable vLLM generation/evaluation requests to use real HyperKV-style KV replacement with synchronous materialization:

1. A request generates normally through vLLM V1 decoder-only text generation.
2. A policy identifies a block-aligned generated-reasoning source span for compression.
3. Core creates a `KVMaterializationJob`, leases source raw blocks, and reserves invisible target blocks.
4. Core sends a generic worker materialization command to the worker owning the request.
5. A plugin-registered worker materializer runs HyperKV compression on GPU and writes generated KV tensors into the reserved target blocks.
6. The worker returns a typed result.
7. Core commits the target blocks into the request's visible layout at a scheduler-safe boundary and retires the raw source blocks.
8. The request resumes generation.

The success state is a vLLM fork where Countdown/LinSys/AIME-style generation/evaluation can run through vLLM with HyperKV compression in barrier mode, without using the repo-owned HuggingFace/FlexAttention custom generation loop for the first smoke path.

## Non-goals

- Do not use this feature for reasoning data generation scripts in this track.
- Do not implement compression-generation overlap in this track.
- Do not allow plugins to mutate `KVCacheManager`, block pools, scheduler request maps, or worker block-table rows directly.
- Do not put HyperKV checkpoint/model logic into vLLM core.
- Do not support CPU fallback behavior.
- Do not support prefix caching, speculative decoding, pipeline parallelism, context parallelism, prompt logprobs, prompt embeddings, multimodal requests, or V2 runner for dynamic materialization requests.
- Do not implement H2O/SnapKV-style attention/saliency signal collection in this track. Reserve design space for a future `KVSignalCollector`-like hook if needed.
- Do not require a stable public upstream API for these experimental contracts yet.
- Do not push commits to remote branches unless explicitly requested.

## Requirements

### Core/plugin ownership boundary

- Core vLLM must keep `KVMaterializationJob`, `KVMaterializationIntent`, `KVMaterializationResult`, `KVVisibleSegment`, and related layout contracts as shared core/fork contracts imported by plugins.
- Core vLLM must own allocation, source leases, target reservations, block-table rewrites, layout commit/rollback, worker transport, worker result validation, and cleanup.
- Plugins may register policies and worker materializers, inspect typed request/job/context metadata, and return typed decisions/results.
- Plugins must not directly mutate `KVCacheManager`, block pools, request block tables, scheduler state, or worker row state.
- HyperKV must integrate as an out-of-tree policy/materializer implementation through generic registration hooks.

### Worker-side materializer interface

- Add a generic worker-side materializer protocol, tentatively named `KVWorkerMaterializer`.
- Add a generic worker context, tentatively named `KVMaterializationContext`, that exposes only constrained materialization inputs:
  - request ID;
  - materialization job ID;
  - source logical span;
  - source physical block IDs or read-only source view metadata;
  - target physical block IDs or write-only target view metadata;
  - target token count;
  - cache geometry: layer count, KV head count, head dim, block size, cache group assumptions;
  - dtype and device;
  - model identity/config metadata required for compatibility checks;
  - plugin `producer_args` / materializer args;
  - optional request token IDs or policy-side metadata when approved for the generation policy.
- The context must not expose allocator mutation methods.
- Worker materializer registration must be re-entrant and deterministic, similar to `KVLayoutRegistry.register_policy(...)`.
- The registry should keep current policy/control-side registration and add a worker-materializer registration path without making core names HyperKV-specific.

### Scheduler-to-worker materialization transport

- A policy may emit a `KVMaterializationIntent` with `commit_mode="barrier"`.
- Core must validate the intent, lease source blocks, reserve target blocks, and create a `KVMaterializationJob` before any worker mutation begins.
- Scheduler output must carry materialization commands to the owning worker/model runner.
- Worker output must carry `KVMaterializationResult` objects, including failure errors and plugin metadata.
- The affected request must not schedule further decode tokens while its required barrier materialization job is pending.
- Other requests may continue scheduling when resources allow.
- Whole-engine blocking may exist only as an explicit debug option if approved; it must not be the default behavior.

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
- The first supported HyperKV compression path should be blockwise causal-token generated KV if that is the checkpoint family being evaluated.
- Unsupported HyperKV variants must fail with clear errors before generation mutates cache layout.
- Compression should operate on block-aligned source spans in the first implementation.
- The plugin must return metadata sufficient to audit source span, generated-KV count, compression latency, position mode, checkpoint identity, and any HyperKV-specific compression path.

### Reasoning-aware policy for eval/generation

- Add or support an out-of-tree policy that triggers HyperKV materialization for generated reasoning spans, not prompt spans.
- The policy must keep prompt KV raw and visible.
- The policy must stop requesting compression after the reasoning-end marker has been generated.
- The policy must retain a live generated tail according to explicit configuration.
- The policy must avoid compressing a trailing token prefix that could still become the reasoning-end marker.
- The policy must make block-alignment behavior explicit: either source spans are selected only at block boundaries, or non-aligned trigger points are rounded/rejected according to approved semantics.
- The policy must record enough metadata for Countdown/LinSys/AIME result artifacts to explain each compression event.

### Position semantics

The phase-1 implementation supports compact physical KV slots while preserving logical/original model positions for generated tokens. HyperKV evaluation introduces a second possible semantics: a compressed position timeline where old compressed memory consumes fewer logical model positions than the raw source span.

Two position modes are candidates:

- `logical_original`: live generated tokens keep their original transcript/RoPE positions. Materialized KV may represent a raw source span physically compactly, but future decode tokens continue using raw logical positions.
- `compressed_timeline`: materialized KV consumes `target_token_count` model positions, and later live generated tokens shift left in model-position space relative to the raw transcript. Token lookup/output still uses the full transcript, but worker-supplied `position_ids` no longer equal `num_computed_tokens`.

If `compressed_timeline` is included in this track, core must additionally support:

- a per-request model-position timeline separate from transcript positions and physical slot positions;
- explicit model position IDs for materialized target KV segments;
- explicit model position IDs for future scheduled decode tokens after each compression commit;
- scheduler output of per-token model positions for dynamic requests;
- worker/model-runner use of those explicit positions instead of deriving positions only from `num_computed_tokens`;
- validation that visible segment position metadata length and target token counts match;
- tests showing token lookup/output remains transcript-based while attention/RoPE positions follow the compressed timeline.

`compressed_timeline` is meaningfully more complex than `logical_original`, but it is still tractable if constrained to barrier materialization, monotonic timelines, one request-local layout epoch at a time, and no overlap.

### Eval integration scope

- This track should target generation/evaluation, not data generation.
- The first user-facing integration may be either:
  - a standalone vLLM smoke/eval script that proves HyperKV sync materialization on a tiny Countdown-like prompt; or
  - an RCM eval backend that reuses existing Countdown/LinSys/AIME metric/artifact code while replacing the custom generation loop with vLLM generation.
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
- position mode;
- status;
- actionable error on failure.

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
- A scheduler-created materialization job reaches the owning worker as a command with reserved target blocks and leased source blocks.
- The affected request stalls in barrier mode while the worker materializer runs.
- Other requests remain schedulable during per-request barrier materialization when resources allow.
- A worker materializer can write generated KV tensors into reserved target blocks through a constrained writer/view and cannot mutate allocation state directly.
- Successful worker materialization results commit transactionally: target blocks become visible only after scheduler commit, and source blocks are retired only after commit.
- Failed worker materialization results release target blocks/source leases and either keep the raw layout valid or fail the request according to explicit config.
- Stale worker results cannot commit after request abort, finish, preemption/reset, or incompatible layout epoch change.
- HyperKV plugin/materializer validates model/checkpoint/cache compatibility before writing KV.
- The first HyperKV generation smoke test produces output after at least one real compression/materialization commit.
- Countdown/LinSys/AIME eval integration is not considered complete until decoded output artifacts and metrics can be produced through the existing eval semantics or an explicitly approved replacement artifact contract.
- If `compressed_timeline` is approved for this track, tests prove explicit dynamic position IDs are used for future decode tokens while output/token lookup remains transcript-based.

## Expected behaviors

### Synchronous materialization happy path

A request reaches a configured generated-reasoning compression boundary. The policy emits a barrier materialization intent. Core leases the selected raw source blocks, reserves target blocks, sends a worker command, and blocks only the affected request. The worker materializer writes HyperKV-generated KV into target blocks and returns success. Core commits the new layout, frees retired source blocks, increments the layout epoch, records metrics, and the request resumes decoding.

### HyperKV plugin loading

An out-of-tree package registers a policy and worker materializer through vLLM plugin loading. Requests selecting that policy fail if the plugin is not registered. Duplicate registration of the same object is idempotent; conflicting duplicate registration fails deterministically.

### Worker writer safety

A materializer attempts to write tensors with the wrong layer count, KV head count, head dimension, dtype, device, or target token count. The writer rejects the write before any layout commit. Core releases resources and reports an actionable materialization error.

### Reasoning-end stop condition

A request generates the configured reasoning-end marker. The policy records that the reasoning phase has ended and stops emitting future compression intents. Answer tokens generated after the marker remain raw/live for the rest of the request.

### Source span alignment

A compression boundary occurs at a token index that is not aligned to `block_size`. The policy either delays compression until a block-aligned boundary or emits a clear validation error, depending on the approved source-alignment decision. It must not silently compress a partial block through an unsupported writer path.

### Compressed positioning, if enabled

A request compresses a raw generated span of 512 tokens into 64 generated-KV tokens. Future decode tokens use a compressed model-position timeline, not raw transcript positions. The output transcript still contains all original generated token IDs. Attention reads compact physical slots, RoPE/model position IDs follow the compressed timeline, and sampling penalties/token lookup still use the raw transcript.

### Failure safety

A HyperKV materializer fails after target blocks are reserved. The worker returns a failed result, or core converts an exception into a failed result. Core releases target blocks and source leases, leaves committed raw layout valid unless configured to fail, and emits error metrics. No partially written target block becomes visible to attention.

## Scenario examples

### Scenario 1: Worker materializer command reaches the owning worker

A dynamic request emits a barrier materialization intent for source span `[2048:2560)`. Core creates a `KVMaterializationJob`, reserves target blocks, and includes a worker materialization command in scheduler output. The worker receives the command before any further decode work for that request.

### Scenario 2: Fake worker materializer proves transport and commit

A test-only worker materializer writes deterministic KV data into target blocks and reports success. Core commits the target blocks into the visible layout, retires the source blocks, and the next decode step uses the compacted physical block row.

### Scenario 3: Bad target tensor shape fails safely

A worker materializer returns/generated tensors with a wrong head dimension. The KV writer rejects the write. The request either fails or keeps raw layout according to config. Target blocks are released and never become visible.

### Scenario 4: Real HyperKV materializer compresses one block-aligned chunk

A HyperKV plugin loads compatible modulator weights and compresses one generated-reasoning chunk. The worker writes generated KV into reserved target blocks. Core commits the materialized segment, and generation continues for at least one token after the commit.

### Scenario 5: Reasoning marker stops compression

A Countdown/AIME-style prompt generates reasoning tokens, then emits the reasoning-end marker. Compression events may occur before the marker. After the marker, the policy emits no more materialization intents, and answer generation proceeds without further HyperKV replacement.

### Scenario 6: Per-request barrier does not globally stall independent requests

Two requests are active. Request A hits a HyperKV compression boundary and blocks while the worker materializer runs. Request B remains schedulable and can decode if the scheduler has resources. Request A resumes after commit.

### Scenario 7: Plugin cannot mutate core cache state directly

A HyperKV worker materializer receives a constrained context and writer. It can read allowed source metadata and write reserved target blocks, but it cannot allocate/free blocks or rewrite block-table rows. Core owns the commit.

### Scenario 8: Compressed timeline keeps transcript and model positions separate

If compressed positioning is enabled, a compression commit changes future model position IDs but does not change the output transcript. A test verifies that the next decode token uses the approved compressed position while sampling/output logic still sees the full generated token list.

### Scenario 9: Unsupported HyperKV checkpoint fails before cache mutation

A request selects a HyperKV materializer whose checkpoint uses an unsupported causal-token generator variant or incompatible base-model geometry. Validation fails before source leases/target reservations or before any target write. The error names the unsupported checkpoint/config field.

### Scenario 10: Eval smoke writes comparable artifacts

A tiny Countdown/LinSys/AIME-style eval run uses vLLM generation with at least one HyperKV compression commit and writes decoded outputs plus metrics through the approved eval artifact path. The artifact records materialization metadata for audit.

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
  - Proof: scheduler test with two requests and a slow fake worker materializer; assert only the affected request is skipped.

- Scenario 7: Plugin cannot mutate core cache state directly
  - Proof: protocol/type inspection and runtime test showing materializer receives no allocator/block-table mutation APIs; registry test for worker materializer registration.

- Scenario 8: Compressed timeline keeps transcript and model positions separate
  - Proof: if approved, worker/model-runner tests verifying explicit dynamic position IDs, compact slot positions, and transcript-based token lookup after a compressed commit.

- Scenario 9: Unsupported HyperKV checkpoint fails before cache mutation
  - Proof: plugin validation tests with incompatible config fixtures; assert no target blocks are reserved or writes attempted when early validation fails.

- Scenario 10: Eval smoke writes comparable artifacts
  - Proof: Slurm/H100 smoke command that runs one tiny eval sample and checks decoded text, metrics JSON, and materialization-event metadata exist.

## Constraints / assumptions

- Runtime support remains CUDA-only.
- The first target is vLLM V1 GPU runner, decoder-only text generation, full-attention KV cache, one uniform block size.
- Prefix caching, speculative decoding, pipeline parallelism, context parallelism, prompt logprobs, prompt embeddings, multimodal prompts, and V2 runner remain unsupported for dynamic materialization requests.
- The first materialization source spans are block-aligned.
- HyperKV plugin code may live outside this repository, but this fork must provide the generic core hooks it needs.
- The first implementation may use `vllm.general_plugins`; the design should remain compatible with a future dedicated `vllm.kv_memory_plugins` entry point group.
- Barrier materialization is request-local by default.
- Data-generation scripts are out of scope for this track.
- Exact token parity with the existing RCM custom generation loop is not guaranteed until position mode, block alignment, sampling, and checkpoint compatibility are explicitly matched.

## Risks

- **Worker ownership risk:** worker-side materialization crosses scheduler/worker boundaries and can easily create stale commands or commit results to the wrong request/epoch if IDs and epochs are not validated everywhere.
- **KV tensor layout risk:** writing generated KV into vLLM cache blocks requires exact shape/layout/dtype/device agreement. A silent mismatch would produce incorrect attention without obvious crashes.
- **Position semantics risk:** compressed positioning requires a third timeline in addition to transcript positions and physical slots. Mixing these timelines can corrupt RoPE semantics or sampling/output accounting.
- **Plugin safety risk:** exposing too much worker state to plugins can recreate the unsafe direct-mutation API the core abstraction is meant to prevent.
- **Checkpoint compatibility risk:** HyperKV checkpoints may assume HF/FlexAttention runtime details that are not identical to vLLM model-runner internals.
- **Performance risk:** synchronous compression pauses the affected request and may reduce throughput. This is acceptable for correctness-first phase 2 but must be measured.
- **Eval comparability risk:** block alignment and position-mode choices may make vLLM sync HyperKV outputs differ from the existing RCM custom loop. Differences must be documented rather than hidden.

## Open questions / decisions required before implementation

1. **Compressed positioning scope.** Should phase 2 implement `compressed_timeline` now, or should it start with `logical_original` positions and reserve compressed positioning for a follow-up? Including `compressed_timeline` is substantially more work because scheduler/model-runner must carry explicit dynamic position IDs for future decode tokens.

2. **Exact position mode to match.** If compressed positioning is included, which current RCM mode must be matched first: `cache_logical_size="compressed"`, `cache_logical_size="original"`, `live_text_position_mode="compressed"`, `live_text_position_mode="raw"`, or a narrower combination?

3. **First HyperKV checkpoint family.** Which checkpoint/config family is the first target for the smoke test: blockwise causal-token generated KV only, or another HyperKV variant?

4. **Base-model loading boundary.** Is it acceptable that vLLM loads the base model and the plugin loads only the HyperKV/modulator components, with no second full base model copy? If not, what evidence would justify a second base model copy in the first implementation?

5. **Materializer process placement.** Should the worker materializer run inside the existing vLLM worker/model-runner process, or is a separate helper process acceptable for phase 2? The in-process path avoids GPU tensor IPC but couples plugin state to worker lifecycle.

6. **Source span alignment behavior.** Should non-block-aligned compression trigger points delay until the next block boundary, round outward/inward, or fail fast? Delaying is safest for eval comparability if chunk size can be chosen as a multiple of vLLM block size.

7. **Barrier scope.** Should the first implementation use per-request barrier only, or also add a debug whole-engine barrier mode?

8. **Failure policy.** On HyperKV materializer failure, should the request fail immediately by default, or should it keep raw layout and continue with a recorded fallback? Failing is cleaner for eval validity; fallback is useful for long operational runs.

9. **Initial eval integration path.** Should the first user-visible proof be a standalone vLLM smoke script, or should phase 2 go directly into an RCM `scripts/run_eval.py` backend for Countdown/LinSys/AIME?

10. **Batching for first eval.** Should phase 2 support multiple active requests from the start, or is single-sample eval acceptable for the first HyperKV correctness milestone?

11. **Materialization metadata contract.** Which HyperKV-specific fields must be present in eval artifacts for results to be scientifically usable: checkpoint path/hash, compression chunk index, source raw span, compressed position span, target token count, latency, stage/cache IDs, or others?

12. **Future signal collectors.** Should the core registry reserve names/types for future worker-side signal collectors now, or keep that only in the design notes until a signal-driven eviction method is implemented?
