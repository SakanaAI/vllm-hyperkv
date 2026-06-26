# Track Spec: Async Dynamic KV Layout and Materialization

## Context

This repository is a SakanaAI fork of `vllm-project/vllm` pinned to upstream tag `v0.22.0` on branch `hyperkv/v0.22.0`. The fork is used to develop an upstream-aligned abstraction for dynamic KV-cache retention and asynchronous KV materialization in vLLM V1.

The companion design document is `docs/design/async_dynamic_kv_layout.md`. It proposes a generic vLLM core framework for:

- dynamic KV layout policies;
- virtual/physical block-table separation;
- source-block leases;
- transactional layout commits and rollback;
- asynchronous materialization jobs;
- plugin-registered custom policies/producers.

The upstream-facing abstraction must not be HyperKV-specific. HyperKV is the target out-of-tree producer/policy that proves the async materialization path can compress a sealed raw KV span while vLLM continues generating, then commit the materialized KV at a safe scheduler boundary.

Relevant upstream references:

- vLLM sparse KV RFC: <https://github.com/vllm-project/vllm/issues/12254>
- vLLM cache policy draft PR: <https://github.com/vllm-project/vllm/pull/11928>
- vLLM cache compaction RFC: <https://github.com/vllm-project/vllm/issues/10646>
- vLLM dynamic KV compression RFC: <https://github.com/vllm-project/vllm/issues/10942>
- vLLM hybrid memory allocator RFC: <https://github.com/vllm-project/vllm/issues/11382>
- Existing vLLM design docs: `docs/design/hybrid_kv_cache_manager.md`, `docs/design/paged_attention.md`, `docs/design/plugin_system.md`, `docs/design/nixl_kv_cache_lease.md`

## Goal

Implement, in behavior-driven slices, an experimental vLLM V1 dynamic KV-layout framework that:

1. leaves current vLLM behavior unchanged when disabled;
2. supports block-granular prompt/tail raw-retention baselines;
3. supports transactional virtual-to-physical layout commits;
4. supports asynchronous materialization jobs with barrier and overlap commit modes;
5. exposes a safe plugin boundary for custom policies/producers such as HyperKV;
6. records exact metrics needed to compare raw, barrier, and overlap semantics.

The success state is a codebase where a future HyperKV plugin can request background KV compression/materialization without mutating `KVCacheManager` directly, and where the core framework can be reviewed upstream independently of HyperKV model logic.

## Non-goals

- Do not implement HyperKV model/checkpoint logic inside vLLM core.
- Do not support CPU fallback behavior for dynamic KV runtime paths.
- Do not support speculative decoding, pipeline parallelism, prefix caching, prompt logprobs, or multimodal prompt embeddings for dynamic-layout requests in the first implementation.
- Do not add token-exact partial-block KV compaction in the first implementation; retention/materialization is block-granular.
- Do not compact model/RoPE positions for retained raw KV in the first implementation. Retained raw KV keeps original logical model positions.
- Do not expose low-level allocator mutation APIs to plugins.
- Do not silently fallback to unbounded raw KV when a configured required materialization cannot keep up.
- Do not push commits to remotes as part of this track unless explicitly requested.

## Requirements

### Configuration and validation

- Dynamic KV behavior must be opt-in per request or per experimental engine configuration.
- The default policy must be `none` and must preserve upstream vLLM behavior.
- Unknown policy names and unknown producer names must fail during validation with actionable errors.
- Unsupported feature combinations for dynamic-layout requests must fail fast before runtime mutation begins. Initial unsupported combinations include:
  - speculative decoding;
  - pipeline parallelism;
  - prompt logprobs;
  - prefix caching for the affected request;
  - multimodal prompt embeddings;
  - unsupported attention backends or worker runners;
  - non-block-granular retention.
- Validation errors must name the unsupported feature and the dynamic KV policy that triggered the restriction.

### Core ownership boundaries

- Core vLLM must own allocation, free, source-block leases, target-block reservations, block-table rewrites, layout epoch checks, commit, rollback, and cleanup.
- `CachePolicy` implementations may inspect read-only request/layout metadata and return typed retention or materialization intents.
- `KVSegmentProducer` implementations may receive constrained source and target KV views, submit/poll/cancel jobs, and return typed results.
- Policies/producers must not directly mutate `KVCacheManager`, block pools, scheduler request maps, or worker block-table rows.

### Layout model

- The implementation must separate:
  - full logical transcript positions;
  - visible KV layout positions;
  - compact physical KV slot positions;
  - model/RoPE position IDs;
  - scheduler progress cursors;
  - token lookup positions for sampling/output logic.
- `VirtualBlockTable` must be the core-owned source of truth for committed visible layout in logical token space.
- `PhysicalBlockTable`/worker block-table rows must expose the committed physical block IDs that attention kernels may read.
- Each request with dynamic layout must have a monotonically increasing layout epoch.
- Stale layout updates or materialization results must be rejected if their base epoch is no longer compatible with the request.

### Immediate raw-retention policies

- `prompt_sliding_tail` must retain prompt anchors plus the most recent generated raw tail, rounded to block boundaries according to explicit policy rules.
- `periodic_raw_truncation` must evaluate retention only at configured generated-token intervals and retain prompt anchors plus the most recent generated raw tail.
- Raw-retention commits must update the visible layout and physical block tables transactionally at scheduler-safe points.
- Freed blocks removed by committed retention must not remain visible to attention.
- The full generated transcript and user-visible output must remain intact even when old KV blocks are evicted.

### Async materialization

- A materialization intent must become a core-owned `KVMaterializationJob` only after validation succeeds.
- Job creation must:
  - lease source raw blocks;
  - reserve target blocks that are invisible to attention;
  - record source logical span, target physical spans, producer name, request ID, and base layout epoch;
  - record trigger logical token index and trigger wall-clock time.
- Source raw blocks must remain visible while a job is pending in overlap mode.
- Target blocks must become visible only after the worker reports success and core commits the layout update at a scheduler boundary.
- Failed/cancelled jobs must release target blocks and source leases and must leave the previously committed raw layout valid unless policy/config explicitly fails the request.
- Request finish/abort must cancel pending jobs best-effort and release source/target resources.

### Barrier and overlap commit modes

- `barrier` mode must stop scheduling decode work for the affected request while a required materialization job is pending.
- `overlap` mode must allow the request to continue decoding against the old raw layout while the job is pending, subject to backpressure limits.
- Overlap mode must record compression lag tokens: generated tokens accepted between job trigger and job commit.
- The implementation must make the semantic distinction explicit: tokens generated before commit attended to raw KV, not materialized KV.

### Backpressure

- Async materialization must support limits for:
  - maximum in-flight jobs per request;
  - maximum in-flight jobs globally;
  - maximum reserved target blocks;
  - maximum uncommitted source tokens per request;
  - maximum compression lag tokens.
- When limits are exceeded, the affected request must stall or fail according to explicit policy/config. It must not silently keep growing raw KV beyond configured bounds.

### Worker/model-runner behavior

- Workers must apply committed layout updates before building attention metadata for the next forward pass.
- Worker-side request state must track layout epoch and reject stale updates.
- Block-table row replacement must support committed compact physical layouts, not only append-only growth.
- Token lookup for sampling/output penalties must continue to use the full transcript.
- Cache slot positions must be compact physical positions.
- Model/RoPE position IDs must preserve original logical positions in the first implementation.
- Materialization producer polling must avoid global CUDA synchronization in the normal decode loop.

### Plugin registration

- The first fork implementation may use vLLM's existing `vllm.general_plugins` entry point and an in-process registry for KV policies/producers.
- The upstream-facing API should be compatible with a future dedicated entry point group such as `vllm.kv_memory_plugins`.
- Plugin registration functions must be re-entrant.
- Unknown or duplicate registration behavior must be deterministic and documented.

### Observability

For each dynamic-layout request, the implementation must expose enough state to compute:

- policy name and configuration;
- current layout epoch;
- retained raw token count;
- materialized token count;
- evicted token count;
- number of layout commits;
- number of failed/cancelled materialization jobs;
- current and maximum compression lag tokens;
- source and target block counts.

For each materialization job, the implementation must expose:

- job ID;
- request ID;
- producer name;
- source logical span;
- target token count;
- trigger logical token index;
- commit logical token index when committed;
- latency in milliseconds;
- status and actionable error string on failure;
- enough metadata to distinguish `raw_active`, `raw_leased_compressing`, `materialized_ready`, `committed`, and `raw_retired` lifecycle states.

## Acceptance criteria

- Default vLLM requests with dynamic KV disabled have unchanged behavior and no new visible API requirement.
- Dynamic KV validation rejects unsupported configurations before mutating request/block state.
- A `none` policy produces no layout rewrites and preserves baseline block allocation behavior within measurement noise.
- `prompt_sliding_tail` keeps prompt anchors and a bounded generated raw tail while preserving full output transcript accounting.
- `periodic_raw_truncation` commits retention only at configured trigger boundaries.
- Block-table rows can be replaced with committed compact physical layouts on scheduler and worker sides.
- `VirtualBlockTable` rejects overlapping, unordered, stale, or impossible layouts.
- Source leases prevent source block reuse while a materialization job is pending.
- Successful materialization commits are transactional: target blocks are invisible before commit and visible after commit, while source blocks are freed only after commit.
- Failed/cancelled materialization jobs release target blocks and keep the raw layout valid.
- Barrier mode blocks only the affected request while a required job is pending.
- Overlap mode continues decoding with the old raw layout until commit and records lag tokens exactly.
- Stale job results cannot commit after request abort, request finish, preemption/reset, or incompatible epoch change.
- Plugins can register a policy and producer by name without direct `KVCacheManager` mutation access.
- Metrics/logging/events are sufficient to reconstruct trigger/commit token positions, latency, lag, retained tokens, evicted tokens, and job outcome.
- Tests and/or manual verification prove each approved scenario listed in this spec; no new tests are added without mapping to an approved scenario.

## Expected behaviors

### Default behavior

When no dynamic KV policy is configured, vLLM should allocate, schedule, decode, and free KV cache as it does on the upstream base. The dynamic layout machinery should not require request-level config or plugin registration for the normal path.

### Validation failures

When a request asks for a dynamic KV policy with an unsupported feature, vLLM should reject the request before scheduling it. The error should be deterministic and should name both the unsupported feature and the dynamic KV policy.

### Raw-retention commits

When a raw-retention policy decides to shrink visible KV, core should create a validated new visible layout, rewrite physical block tables at a safe scheduler boundary, free removed blocks, increment the layout epoch, and emit observability data. Attention should never see a partially rewritten layout.

### Full transcript preservation

When old KV blocks are evicted or replaced, the request's transcript, output text, generated token IDs, stop-condition accounting, and token lookup for sampling penalties should still use the full logical sequence.

### Async overlap

When an overlap materialization job is pending, the request should continue decoding against the old committed raw layout. Once the job succeeds, core should commit the materialized segment atomically. Tokens generated before the commit should be recorded as having attended to the raw layout.

### Async barrier

When a barrier materialization job is pending, only the affected request should stop decoding. Other schedulable requests should continue when resources allow. The blocked request should resume only after job success/failure handling produces a valid committed layout or a configured failure action.

### Failure safety

If a producer raises an exception, returns a failure, or is cancelled because the request ended, core should release all resources associated with the job and leave request/block state consistent. Failures should not leak target blocks, source leases, or stale worker rows.

### Plugin safety

A plugin may register names and produce typed outputs, but it should not be able to bypass core validation or mutate global cache state directly. Producer exceptions should be contained and converted into failed materialization results with actionable errors.

## Scenario examples

### Scenario 1: Default request remains unchanged

A decoder-only text request runs without any dynamic KV configuration. vLLM schedules prefill and decode as usual. No policy object is required, no layout rewrites are emitted, and output/token accounting matches the upstream baseline for deterministic sampling.

### Scenario 2: Unsupported dynamic-layout request fails early

A request enables `prompt_sliding_tail` while prefix caching is enabled for that request. Validation rejects the request before it is scheduled. The error states that prefix caching is unsupported for dynamic KV layout and names `prompt_sliding_tail`.

### Scenario 3: Prompt plus sliding generated tail

A request has a prompt and generates beyond the configured tail budget. `prompt_sliding_tail` keeps prompt-anchor blocks plus the most recent generated tail blocks. Older generated raw blocks are freed after the layout commit. The output transcript still contains all generated tokens.

### Scenario 4: Periodic raw truncation cadence

A request uses `periodic_raw_truncation` with `trigger_tokens=768` and `tail_tokens=512`. Generation reaches 767 accepted generated tokens without a retention commit. At 768 accepted generated tokens, the policy emits a retention plan and core commits a prompt-plus-tail layout. The next commit is not attempted until the next trigger boundary unless another explicit policy condition applies.

### Scenario 5: Overlap materialization commits after continued decode

A policy seals source span `[2048:2560)` and requests an overlap materialization job. Core leases the source blocks and reserves target blocks. The request continues decoding with raw KV while the producer runs. The producer succeeds after the request has accepted 40 more tokens. Core commits the materialized segment at the next scheduler boundary, frees the old raw source blocks, and records a 40-token compression lag.

### Scenario 6: Barrier materialization blocks only the affected request

Two requests are running. One request reaches a barrier materialization boundary and remains in the running set but is skipped by per-request backpressure while the job is pending. The other request remains schedulable. When the materialization job succeeds, the blocked request commits the new layout and resumes decoding.

### Scenario 7: Producer failure keeps raw layout valid

A materialization producer fails after target blocks were reserved. Core converts the failure into a failed result, releases target blocks, releases source leases, keeps the raw layout committed, and records a failure metric/error. The policy then either continues raw or fails the request according to explicit configuration.

### Scenario 8: Stale job result is rejected

A materialization job is created at layout epoch 4. Before it completes, the request is aborted or its layout changes incompatibly to epoch 5. The job later reports success. Core rejects the stale result, frees target/source resources if needed, and does not expose the target blocks to attention.

### Scenario 9: Plugin registers a custom producer without cache-manager mutation

An out-of-tree package registers `hyperkv` as a policy and producer through vLLM plugin loading. A request can select `hyperkv` only after registration. The producer receives constrained source/target views and returns `KVMaterializationResult`; it cannot directly call block-pool free/allocate or rewrite request block tables.

### Scenario 10: Backpressure prevents unbounded overlap lag

A slow overlap producer causes compression lag to exceed the configured maximum. The affected request stops scheduling new decode work or fails according to explicit policy/config. Other requests continue when resources allow. Metrics show the limit that was hit and the action taken.

## Evidence plan (scenario → proof)

- Scenario 1: Default request remains unchanged
  - Proof: deterministic tiny-model or scheduler-level integration test comparing dynamic disabled behavior to upstream/no-op behavior; unit assertion that the `none` policy emits no retention/materialization plan.

- Scenario 2: Unsupported dynamic-layout request fails early
  - Proof: validation unit tests for each initially unsupported feature combination, checking error messages include feature name and policy name.

- Scenario 3: Prompt plus sliding generated tail
  - Proof: policy unit tests for block-boundary rounding and retained spans; scheduler/KV-manager test verifying freed block count, epoch increment, and full transcript preservation.

- Scenario 4: Periodic raw truncation cadence
  - Proof: policy unit tests at `trigger_tokens - 1`, `trigger_tokens`, and `2 * trigger_tokens`; integration or scheduler test proving commits occur only at trigger boundaries.

- Scenario 5: Overlap materialization commits after continued decode
  - Proof: dummy async producer test that delays completion while decode steps continue; assertions for source lease, invisible target blocks before commit, committed target blocks after success, and exact lag-token count.

- Scenario 6: Barrier materialization blocks only the affected request
  - Proof: scheduler test with two requests, asserting one running request is skipped by dynamic-KV backpressure while the other remains schedulable, then resumes after commit.

- Scenario 7: Producer failure keeps raw layout valid
  - Proof: dummy producer failure test asserting target block release, source lease release, raw layout preservation, and error/metric emission.

- Scenario 8: Stale job result is rejected
  - Proof: epoch-mismatch and aborted-request unit tests asserting stale results cannot rewrite the visible layout and resources are cleaned up.

- Scenario 9: Plugin registers a custom producer without cache-manager mutation
  - Proof: registry unit test using a fake plugin policy/producer; protocol/type test or runtime guard verifying producer context exposes constrained views rather than allocator mutation APIs.

- Scenario 10: Backpressure prevents unbounded overlap lag
  - Proof: scheduler/materialization-manager test with a deliberately slow dummy producer and low lag/job/block limits; assertions for stall/fail action and metrics.

## Constraints / assumptions

- Initial implementation targets vLLM V1 GPU runner for decoder-only text generation.
- Retention and materialization are block-granular in the first implementation.
- Uniform supported KV block geometry is assumed for early implementation.
- Prefix caching is disabled or rejected for dynamic-layout requests until a dedicated compatibility design exists.
- Model/RoPE positions remain original logical positions for retained raw KV.
- HyperKV-specific model code is out-of-tree and should integrate through the generic plugin/policy/producer API.
- Core APIs should align with upstream RFC terms: `CachePolicy`, `VirtualBlockTable`, `PhysicalBlockTable`, `add_tokens_prefill`, and `add_tokens_decode`.
- GPU-dependent tests may require Slurm and should not be replaced by CPU fallback behavior.
- The first implementation should prefer a clean error over a silent fallback when a dynamic-layout invariant is violated.

## Risks

- **Correctness risk:** mixing logical positions, physical slots, and model position IDs can cause attention to read wrong KV or use invalid RoPE semantics.
- **Concurrency risk:** async producers can expose partially written target blocks unless commit is gated by completion events and scheduler-boundary validation.
- **Resource leak risk:** failure/cancellation paths can leak target blocks or source leases if cleanup is not centralized in core.
- **Upstreamability risk:** HyperKV-specific names or assumptions in core APIs can make the abstraction harder to upstream.
- **Performance risk:** no-op/default requests may regress if policy hooks or layout abstractions run in hot paths when disabled.
- **Scheduler risk:** barrier/backpressure states can starve requests or interact poorly with preemption if request states are not explicit.
- **Test risk:** dummy producers may prove lifecycle mechanics but not quality behavior of real HyperKV; the spec requires lifecycle correctness first.
- **Maintenance risk:** supporting unsupported features through implicit compatibility branches would make the state space too large before core invariants are stable.

## Approved design decisions

Tan approved the default decisions on 2026-06-26.

1. **Request-facing configuration surface.** Begin with an experimental typed internal config carried through request metadata; avoid stabilizing a public API until the lifecycle is stable.
2. **Built-in baseline policies.** Implement `prompt_sliding_tail` and `periodic_raw_truncation` in the fork. For a later upstream PR, lead with the smallest broadly useful policy.
3. **Prompt retention.** The first sliding/truncation baselines apply to generated KV only and keep raw prompt anchor blocks. Because retention is block-granular, prompt-anchor blocks may include early generated tokens when the prompt does not end on a block boundary.
4. **Partial-block handling.** Round conservatively to block boundaries and expose rounding behavior in metrics; do not implement partial-block copying in the first implementation.
5. **Plugin entry point group.** Use `vllm.general_plugins` in the fork and design the registry so it can later move to `vllm.kv_memory_plugins` without changing policy/producer contracts.
6. **Required materialization failure policy.** Fail fast unless a policy explicitly opts into raw fallback; this prevents misleading overlap/compression metrics.
7. **Epoch compatibility.** Increment layout epochs on committed layout rewrites, not on every appended token. Async jobs should use an explicit compatibility predicate so overlap token appends do not invalidate a job when the leased source span remains unchanged.
8. **Position semantics.** Retained raw KV keeps original logical model/RoPE positions. Physical cache slots may be compact, but model positions are not compacted in the first implementation.
9. **Backpressure action.** Stall the affected request when overlap lag exceeds the configured limit; fail only if an explicit hard timeout/failure threshold is configured.
10. **Observability surface.** Start with internal structured events and counters; promote stable public metrics after names and semantics settle.
