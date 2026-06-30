# Async Dynamic KV Layout and Materialization

!!! warning "Design draft"
    This document is a design/spec draft for a vLLM fork based on `v0.22.0`.
    It is written to stay close to upstream vLLM concepts and earlier upstream
    RFCs while keeping HyperKV-specific implementation out of core vLLM.

## Summary

This design adds a modular KV-cache layout layer that can support simple
retention baselines first and asynchronous custom KV materialization later.
The immediate baselines are:

1. **Prompt-anchored sliding tail**: keep the original prompt/anchor tokens and
   the last `X` generated raw tokens.
2. **Periodic raw truncation**: after every `Y` generated tokens, keep the
   prompt/anchors and the last `X` generated raw tokens.

The end goal is an out-of-tree **HyperKV** plugin that can compress a sealed raw
KV span in the background while vLLM continues decoding, then atomically commit
compressed/generated KV memory into the request layout once the job succeeds.

Implementation status in this fork as of 2026-06-30: the first materialization
path is synchronous/barrier per affected request. vLLM core exposes generic
worker-materialization jobs, source leases, target reservations, a constrained
KV target writer, typed worker results, and memory/latency snapshots. HyperKV is
implemented out of tree in RCM through the vLLM plugin registry. Worker setup
failures, materializer failures, and unsupported cache layouts return typed
failed materialization results so the scheduler can roll back request-local
state instead of relying on engine-level exceptions. Same-request overlap and
compressed live-text position semantics remain future work.

The upstreamable part is not HyperKV. The upstreamable part is a generic,
validated, low-overhead framework for:

- dynamic KV layout policies;
- physical/virtual KV-block mapping;
- block leases and row rewrites;
- asynchronous KV materialization jobs;
- transactional layout commit and rollback;
- plugin registration for custom policies/producers.

HyperKV should be implemented as an external policy/producer that uses those
interfaces, not as core vLLM logic.

## Upstream alignment

This proposal intentionally reuses the vocabulary and shape of upstream vLLM
work where possible.

Relevant upstream references:

- [RFC: Sparse KV cache management framework](https://github.com/vllm-project/vllm/issues/12254)
  proposed a `CachePolicy` interface, `PhysicalBlockTable`, `VirtualBlockTable`,
  sliding-window and sparse policies, per-layer cache management, and optional
  attention-weight feedback.
- [Draft PR: Cache policy framework](https://github.com/vllm-project/vllm/pull/11928)
  implemented an early version for vLLM V0 and described `CachePolicy` as a
  policy layer that asks an allocator for blocks but does not become the block
  allocator itself.
- [RFC: Support KV Cache Compaction](https://github.com/vllm-project/vllm/issues/10646),
  [RFC: Dynamic KV Cache compression based on vLLM framework](https://github.com/vllm-project/vllm/issues/10942),
  and [RFC: Hybrid Memory Allocator](https://github.com/vllm-project/vllm/issues/11382)
  are related prior discussions.
- Existing docs for [Hybrid KV Cache Manager](hybrid_kv_cache_manager.md),
  [Plugin System](plugin_system.md), and [NIXL KV Cache Lease Renewal](nixl_kv_cache_lease.md)
  already contain concepts we should reuse: KV-cache groups, plugin entry
  points, lifecycle hooks, and leased KV blocks.

Design choices made for upstreamability:

- Use neutral names such as `CachePolicy`, `VirtualBlockTable`,
  `KVMaterializationJob`, and `KVLayoutCommit`; do not put `HyperKV` in core
  APIs.
- Keep the default no-op path equivalent to current vLLM behavior with no extra
  per-token hot-path work when dynamic layout is disabled.
- Keep allocation/free/rewrite authority inside vLLM core. Plugins return typed
  intents/results; plugins do not directly mutate `KVCacheManager`.
- Ship at least one small built-in policy so the abstraction is not unused.
- Mark asynchronous materialization and custom producers experimental until the
  API is proven by multiple policies.

## Existing-work lessons

KV eviction/compression literature mostly provides selection policies, while
serving systems provide async movement/offload machinery. The missing piece is a
transactional bridge between the two.

| Source | Useful idea | Design implication |
| --- | --- | --- |
| StreamingLLM | Keep attention sinks plus local window. | Model anchors as first-class retained ranges. |
| H2O, Scissorhands, FastGen | Importance/head-specific retention. | `CachePolicy` should optionally consume scores and support per-layer/per-head behavior later. |
| SnapKV, PyramidKV | Prefill-time KV reduction and layer-varying budgets. | Add a `prefill_finalize` planning hook and allow per-KV-group budgets. |
| Quest, InfLLM | Page/block-level retrieval and memory units. | Keep page metadata sidecars and allow future retrieval/prefetch jobs. |
| KIVI, CacheGen | Compressed KV representations. | Separate selection/layout from encoding/materialization. |
| vLLM KV connector, SGLang HiCache, LMCache, Mooncake, InfiniGen | Async KV movement/prefetch/offload. | Use async job lifecycle, leases, events, and backpressure. |
| TensorRT-LLM retention priority/TTL | User-facing retention hints. | Public API can expose hints/policies without exposing core mutation. |
| MemServe | Insert/transfer-with-insert API. | Treat generated/compressed KV insertion as a committed layout update. |

Most academic methods do not overlap compression with decode. Most serving
systems move full KV blocks asynchronously but do not define a semantic
"compress old raw KV and atomically replace it later" transaction. This design
adds that transaction explicitly.

## Goals

- Support prompt-anchored sliding-tail and periodic raw-truncation baselines on
  vLLM V1.
- Preserve the full output transcript even when the live KV layout is truncated
  or compressed.
- Split logical token timeline, physical KV slot positions, and model position
  IDs so policies can compact physical storage without lying about logical
  positions.
- Allow asynchronous KV materialization to overlap with continued generation.
- Provide clear commit/rollback semantics for generated or compressed KV.
- Provide an out-of-tree plugin path for HyperKV and similar custom producers.
- Make the design reviewable upstream as incremental PRs.
- Provide enough observability to compare exact barrier mode against overlapped
  mode.

## Non-goals for the first upstreamable implementation

- Implement HyperKV inside vLLM core.
- Support every attention backend or every runner in the first PRs.
- Support token-exact arbitrary eviction inside a KV block. The first version is
  block-granular.
- Support compact-replay RoPE for retained raw KV. Retained raw K/V were already
  encoded at their original positions; compact replay requires recomputation or
  key rotation and should be a later feature.
- Support speculative decoding, pipeline parallelism, prompt logprobs, prefix
  caching, or multimodal requests for dynamic-layout requests in the first
  version.
- Add CPU fallback paths for CUDA runtime behavior.

## Terminology

**Logical transcript**
: The full request token sequence: prompt tokens plus every accepted generated
  token. It is monotonically append-only until the request finishes. This is the
  source of user-visible output and stop-condition accounting.

**Visible KV layout**
: The ordered sequence of KV segments that attention may see for a request at a
  given layout epoch. It may be shorter than the logical transcript.

**Physical KV layout**
: The actual vLLM block IDs and slot positions that store the visible KV layout.
  This layout should usually be compact even if logical token positions contain
  gaps.

**Model position IDs**
: The position IDs passed to the model/RoPE code for scheduled tokens. The first
  implementation should use original logical positions for generated tokens.

**VirtualBlockTable**
: A core-owned logical-to-segment mapping exposed read-only to policies. It
  answers: for logical token range `[a:b)`, is the KV live as raw blocks,
  generated blocks, external/tiered KV, or absent?

**PhysicalBlockTable**
: The block IDs currently exposed to attention kernels for a request/KV-cache
  group. This aligns with upstream RFC wording and maps onto vLLM's existing
  worker block-table rows.

**Layout epoch**
: A monotonically increasing per-request integer. Async jobs are created against
  an epoch and can only commit if the request is still compatible with that
  epoch.

**Source lease**
: A temporary hold on raw source blocks while an async materialization job reads
  them. Leased blocks cannot be freed or reused until the job finishes, fails,
  or is cancelled.

**Materialization job**
: A background job that writes a non-default KV segment into vLLM-allocated
  target slots. HyperKV compression is one kind of materialization job.

## High-level architecture

```text
request accepted tokens
        |
        v
+-------------------+       +-------------------------+
| CachePolicy       | ----> | retention/materialize   |
| (core or plugin)  |       | intents                 |
+-------------------+       +-------------------------+
        |                                |
        | immediate retention            | async producer needed
        v                                v
+-------------------+       +-------------------------+
| KVLayoutManager   |       | KVMaterializationManager|
| + KVCacheManager  |       | source leases, targets  |
+-------------------+       +-------------------------+
        |                                |
        | layout commit                  | worker producer jobs
        v                                v
+-------------------+       +-------------------------+
| worker block      | <---- | producer completion     |
| tables + metadata |       | results                 |
+-------------------+       +-------------------------+
        |
        v
attention sees only committed layouts
```

Core owns validation and mutation. Policies and producers are replaceable.

### Components

#### `CachePolicy`

A per-request policy object that decides *what should happen* when tokens are
accepted or when a request reaches a lifecycle boundary.

The policy may emit:

- no change;
- an immediate raw retention plan;
- a materialization intent that needs a producer;
- a barrier request that pauses the request until materialization completes.

The policy must not allocate blocks, free blocks, or mutate block tables.

#### `VirtualBlockTable`

A core data structure that records the committed visible layout in logical token
space. It is the stable source of truth for what the request can attend to.

It stores ordered segments such as:

- prompt anchors backed by raw KV blocks;
- recent generated raw KV blocks;
- generated/compressed KV blocks produced by a materializer;
- future external/tiered KV references.

#### `KVLayoutManager`

A core helper, likely owned by or adjacent to `KVCacheManager`, that converts
policy plans into validated mutations:

- validates segment order and non-overlap;
- verifies source blocks belong to the request;
- reserves or releases blocks;
- rewrites per-request physical block-table rows;
- increments the layout epoch;
- emits worker `KVLayoutUpdate` payloads.

#### `KVMaterializationManager`

A scheduler/worker bridge that owns async job lifecycle:

- creates job IDs;
- leases source blocks;
- allocates target blocks;
- sends jobs to the worker-side producer;
- polls completion results;
- commits successful jobs through `KVLayoutManager`;
- releases target/source blocks on failure or cancellation;
- enforces backpressure.

#### `KVSegmentProducer`

An optional plugin component that writes custom KV data into target slots. A
producer receives read-only source views and writable target views provided by
core. It must not own global block allocation.

HyperKV is a producer.

## Data contracts

The names below are illustrative. Exact module placement should be decided in
implementation, but these types should remain data-only and serializable where
scheduler/worker boundaries require it.

### Request configuration

For early experimentation, this can be passed through `SamplingParams.extra_args`
under a reserved key. For upstream, it should become a typed request-level
configuration after the API stabilizes.

```python
@dataclass(frozen=True)
class KVMemoryConfig:
    policy: str = "none"
    policy_args: Mapping[str, object] = field(default_factory=dict)
    commit_mode: Literal["immediate", "barrier", "overlap"] = "immediate"
    max_inflight_jobs_per_request: int = 1
    max_compression_lag_tokens: int | None = None
    disable_prefix_cache: bool = True
```

### Logical and physical ranges

```python
@dataclass(frozen=True)
class LogicalTokenSpan:
    start: int
    end: int

@dataclass(frozen=True)
class PhysicalKVSpan:
    kv_cache_group_id: int
    block_ids: tuple[int, ...]
    token_count: int
```

### Visible segments

```python
@dataclass(frozen=True)
class KVVisibleSegment:
    kind: Literal["raw", "materialized", "external"]
    logical_span: LogicalTokenSpan
    physical_token_count: int
    physical_spans: tuple[PhysicalKVSpan, ...]
    model_position_mode: Literal["logical_original", "explicit"] = "logical_original"
    explicit_position_ids: tuple[int, ...] | None = None
    producer_name: str | None = None
    producer_metadata: Mapping[str, object] = field(default_factory=dict)
```

### Policy outputs

```python
@dataclass(frozen=True)
class KVRetentionPlan:
    request_id: str
    base_epoch: int
    visible_segments: tuple[KVVisibleSegment, ...]
    reason: str

@dataclass(frozen=True)
class KVMaterializationIntent:
    request_id: str
    base_epoch: int
    source_span: LogicalTokenSpan
    target_token_count: int
    producer_name: str
    commit_mode: Literal["barrier", "overlap"]
    reason: str
```

### Materialization jobs

```python
@dataclass(frozen=True)
class KVMaterializationJob:
    job_id: str
    request_id: str
    base_epoch: int
    source_span: LogicalTokenSpan
    source_spans: tuple[PhysicalKVSpan, ...]
    target_spans: tuple[PhysicalKVSpan, ...]
    target_token_count: int
    producer_name: str
    producer_args: Mapping[str, object]
```

```python
@dataclass(frozen=True)
class KVMaterializationResult:
    job_id: str
    request_id: str
    status: Literal["success", "failed", "cancelled"]
    error: str | None = None
    producer_metadata: Mapping[str, object] = field(default_factory=dict)
```

### Worker layout updates

```python
@dataclass(frozen=True)
class KVLayoutUpdate:
    request_id: str
    epoch: int
    block_ids_by_group: tuple[tuple[int, ...], ...]
    physical_token_count: int
    logical_token_count: int
    model_position_mode: Literal["logical_original", "explicit"]
    explicit_position_ids: tuple[int, ...] | None = None
```

The first implementation should keep `explicit_position_ids=None` and use
`logical_original` model positions.

## Policy interface

This interface mirrors the upstream RFC's `CachePolicy` intent while adding
async materialization as an optional output.

```python
class CachePolicy(Protocol):
    def init_request(self, meta: KVRequestMeta) -> KVPolicyState:
        ...

    def add_tokens_prefill(
        self,
        state: KVPolicyState,
        accepted: AcceptedTokens,
        layout: VirtualBlockTable,
        pressure: KVCachePressure,
    ) -> KVRetentionPlan | KVMaterializationIntent | None:
        ...

    def add_tokens_decode(
        self,
        state: KVPolicyState,
        accepted: AcceptedTokens,
        layout: VirtualBlockTable,
        pressure: KVCachePressure,
    ) -> KVRetentionPlan | KVMaterializationIntent | None:
        ...

```

`add_tokens_prefill` and `add_tokens_decode` intentionally preserve the upstream
RFC/PR hook names. Implementations can share a private helper for common logic,
but the public policy surface should keep those names to make rebasing and
upstream review easier. Layout/failure observer hooks are future work; the
current implementation records core-owned events and stats instead of calling
policy callbacks.

## Producer interface

A producer is loaded in worker processes. A policy can request a producer by
name, but core decides whether the request is allowed and creates the actual
job.

```python
class KVSegmentProducer(Protocol):
    name: str

    def supports(self, request_meta: KVRequestMeta, job: KVMaterializationJob) -> bool:
        ...

    def submit(
        self,
        jobs: Sequence[KVMaterializationJob],
        context: KVProducerContext,
    ) -> Sequence[KVJobHandle]:
        ...

    def poll(self) -> Sequence[KVMaterializationResult]:
        ...

    def cancel(self, job_ids: Collection[str]) -> None:
        ...
```

`KVProducerContext` exposes only constrained views:

- source KV slot views for leased raw blocks;
- target KV slot views for allocated target blocks;
- model/layer metadata needed by the producer;
- CUDA stream/event helpers.

It does not expose the allocator or mutable request maps.

## Plugin registration

vLLM already has `vllm.general_plugins`, loaded in multiple processes. The
first fork implementation can use that group and register into a new in-process
registry:

```python
def register():
    from vllm.v1.kv_layout.registry import KVLayoutRegistry
    from vllm_hyperkv.policy import HyperKVPolicy
    from vllm_hyperkv.producer import HyperKVProducer

    KVLayoutRegistry.register_policy("hyperkv", HyperKVPolicy)
    KVLayoutRegistry.register_producer("hyperkv", HyperKVProducer)
```

For upstream, a dedicated entry point group is cleaner:

```toml
[project.entry-points."vllm.kv_memory_plugins"]
hyperkv = "vllm_hyperkv:register"
```

The plugin function must be re-entrant, matching current vLLM plugin guidance.

## Position semantics

The first implementation should separate three vectors:

1. **token lookup positions**: where to read token IDs from the full transcript;
2. **cache slot positions**: compact physical positions used to map scheduled
   tokens into block-table slots;
3. **model position IDs**: positions passed to the model/RoPE.

Current vLLM often treats these as the same value. Dynamic KV layout makes that
unsafe.

Initial supported mode:

- physical KV storage is compacted;
- model position IDs preserve original logical positions;
- output transcript remains full and append-only.

Why not compact model positions initially? Retained raw K/V have already been
RoPE-encoded at their original positions. Replaying them at compact positions
would require recomputing retained K/V or applying a correct key-position
transform. That should be a later, explicit feature.

## Lifecycle: immediate raw retention

Immediate retention policies do not need materialization jobs.

Example: prompt-anchored sliding tail with `tail_tokens=512` and block size `16`.

1. Request decodes normally.
2. After accepted decode tokens, `CachePolicy.add_tokens_decode` decides the
   retained layout should be prompt anchors plus the most recent generated tail.
3. `KVLayoutManager` validates that the retained raw spans are block-aligned or
   rounds conservatively according to policy configuration.
4. `KVCacheManager` frees raw blocks outside the retained layout.
5. Worker receives `KVLayoutUpdate` and replaces the request's block-table row.
6. Next decode uses the committed compact physical layout.

The policy must record whether it rounded retention upward/downward to block
boundaries for observability.

## Lifecycle: asynchronous materialization

Asynchronous materialization is required for HyperKV and any producer with
non-trivial latency.

```text
raw_active
  -> raw_leased_compressing
  -> materialized_ready
  -> committed
  -> raw_retired
```

### Overlap mode

Overlap mode allows generation to continue while compression runs.

1. Policy seals a source span, for example generated tokens `[2048:2560)`.
2. Core creates a `KVMaterializationJob`:
   - source raw blocks are leased;
   - target blocks are allocated but not visible;
   - job records the current layout epoch.
3. Worker producer starts async work on a separate CUDA stream or executor.
4. Request continues decoding against the current raw layout.
5. Worker reports success.
6. At a scheduler boundary, core verifies:
   - request still exists;
   - job epoch is compatible;
   - source blocks are still leased and valid;
   - target blocks are fully written.
7. Core commits the layout swap:
   - removes raw source segment from visible layout;
   - inserts materialized segment;
   - rewrites physical block tables;
   - increments layout epoch.
8. Core retires the old raw source blocks and releases leases.

Tokens generated between job trigger and job commit attended to the raw source
span, not the compressed span. This is a deliberate semantic of overlap mode and
must be recorded.

### Barrier mode

Barrier mode stalls the request at the compression boundary until the job
commits. It provides cleaner semantics for quality comparisons but lower
throughput.

If a barrier job is pending, the scheduler leaves the request in `RUNNING` but
returns a per-request backpressure decision that skips further decode work for
that request until the job succeeds or fails. This avoids adding a second queue
lifecycle for an experimental path while still making the stall explicit and
observable.

### Failure and cancellation

If a materialization job fails:

- target blocks are released;
- source leases are released;
- visible layout remains raw;
- core records a failure event/stat for observability;
- request either continues raw, stalls, or fails according to policy/config.

If a request finishes or aborts while jobs are pending:

- jobs are cancelled best-effort;
- target blocks are released;
- source blocks are released as part of normal request free.

## Backpressure

Overlap mode needs backpressure because slow producers can let raw KV grow
without bound.

Required limits:

- `max_inflight_jobs_per_request`;
- `max_inflight_jobs_total`;
- `max_reserved_target_blocks`;
- `max_uncommitted_source_tokens_per_request`;
- `max_compression_lag_tokens`.

Default behavior should be fail-closed or stall the affected request when a
policy has declared that compression is required. Silent fallback to unbounded
raw generation would make research results misleading.

Recommended first behavior:

- raw baseline policies commit immediately and do not use backpressure;
- async policies stall a request when `max_compression_lag_tokens` is exceeded;
- failed required materialization marks the request failed unless policy opts
  into raw fallback explicitly.

## Scheduler integration

At each scheduler step:

1. Start a new KV-layout step.
2. Poll completed materialization jobs.
3. Commit successful jobs whose requests are still valid.
4. Release failed/cancelled jobs.
5. Enforce backpressure and mark requests blocked if necessary.
6. Schedule normal running/waiting requests.
7. After model outputs are processed and accepted tokens are appended, call the
   request's `CachePolicy.add_tokens_prefill` or `CachePolicy.add_tokens_decode`
   hook, matching the current phase.
8. Apply immediate retention plans or create materialization jobs.
9. Emit metrics/events.

The scheduler should own request-level state transitions. Workers should not
independently decide when a layout becomes visible.

## KV-cache manager requirements

`KVCacheManager` or a nearby helper needs new primitives:

- return current per-request physical block spans by logical range;
- lease and unlease blocks for a request;
- allocate target blocks that are invisible until commit;
- replace a request's block list for a KV-cache group;
- free blocks removed by a committed layout;
- validate that all groups remain consistent with the `KVCacheConfig`;
- expose precise block IDs to worker `KVLayoutUpdate` payloads.

These primitives should be internal. Public/custom policy code should not call
low-level block pool methods directly.

## Worker/model-runner requirements

The worker needs to apply committed layout updates before building attention
metadata for the next forward pass.

Required worker changes:

- replace or rewrite per-request block-table rows, not only append rows;
- keep full transcript token IDs for output/sampling penalties while reading
  scheduled input tokens by logical positions;
- compute compact cache slot positions separately from model position IDs;
- carry layout epoch in cached request state;
- reject stale layout updates;
- route materialization jobs to the registered producer;
- report job completion without synchronizing the whole device.

CUDA stream/event requirements:

- source raw KV writes must complete before a producer reads them;
- producer writes target KV on a stream/event known to core;
- commit can only expose target blocks after the completion event;
- normal decode should not call global `torch.cuda.synchronize()` just to poll
  materialization.

## Built-in policies

### `none`

Default policy. Equivalent to current vLLM behavior.

Acceptance criteria:

- no additional request-visible behavior;
- no dynamic layout metadata allocated on hot path unless enabled;
- existing tests continue to pass.

### `prompt_sliding_tail`

Keeps prompt anchors plus the most recent generated tail.

Configuration:

```python
{"tail_tokens": 512, "anchor_prompt_tokens": "all"}
```

Initial restrictions:

- block-granular retention;
- decoder-only text models;
- prefix caching disabled for these requests.

### `periodic_raw_truncation`

Every `trigger_tokens` accepted generated tokens, retains prompt anchors plus
`tail_tokens` most recent generated tokens.

Configuration:

```python
{"tail_tokens": 512, "trigger_tokens": 768, "anchor_prompt_tokens": "all"}
```

This baseline intentionally creates a retention/compression-event cadence that
HyperKV can later share.

### Future built-in: `sink_plus_window`

StreamingLLM-style first `N` sink tokens plus recent window. This is a useful
non-HyperKV policy if upstream maintainers want a broadly known example.

## HyperKV end state

HyperKV should be an out-of-tree package that registers:

- `HyperKVPolicy`: decides which generated reasoning spans should be compressed
  and when;
- `HyperKVProducer`: runs the HyperKV model/code on leased raw KV/source tokens
  and writes generated KV into vLLM-allocated target blocks.

End-state behavior:

1. Request starts with `policy="hyperkv"` and `commit_mode="overlap"` or
   `"barrier"`.
2. Raw reasoning chunks accumulate.
3. Policy seals a chunk and submits a materialization intent.
4. HyperKV producer compresses the chunk asynchronously.
5. vLLM continues generation in overlap mode, bounded by lag/backpressure.
6. When compression succeeds, vLLM commits the compressed KV segment and frees
   the old raw chunk.
7. Artifacts/metrics record trigger position, commit position, latency, lag,
   source-token count, generated-KV token count, and bytes retained/freed.

HyperKV-specific checkpoint loading, tensor shapes, model code, and quality
fallbacks remain outside vLLM core.

## Observability

Dynamic KV layout must emit enough data to debug correctness and compare
policies.

Per request:

- policy name and configuration;
- layout epoch;
- retained raw token count;
- materialized token count;
- evicted token count;
- number of layout commits;
- number of failed/cancelled materialization jobs;
- current compression lag in tokens;
- max compression lag in tokens;
- source and target block counts.

Per materialization job:

- job ID;
- request ID;
- producer name;
- source logical span;
- target token count;
- trigger logical token index;
- commit logical token index;
- latency milliseconds;
- status and error string;
- CUDA memory impact if available.

KV cache events should include enough metadata for external observers to know
whether a block is raw, leased, target-pending, materialized, committed, or
retired.

## Initial compatibility restrictions

The first implementation should fail fast if any unsupported feature is enabled
for a dynamic-layout request.

Required initial restrictions:

- V1 GPU model runner only;
- decoder-only text generation only;
- no speculative decoding;
- no pipeline parallelism;
- no prompt logprobs;
- no prefix caching for dynamic-layout requests;
- no multimodal prompt embeddings;
- uniform supported KV-cache block geometry;
- block-granular retention only;
- original logical model positions only.

These restrictions can be relaxed after the core invariants are tested.

## Acceptance criteria

### No-op behavior

- A request with `policy="none"` produces the same scheduling, block allocation,
  and generated outputs as current vLLM for deterministic sampling.
- The default path does not allocate dynamic-layout state or call policy hooks in
  the per-token hot path unless enabled.

### Immediate raw retention

- `prompt_sliding_tail` keeps prompt anchors and a bounded generated tail.
- `periodic_raw_truncation` commits only at configured trigger boundaries.
- Full transcript output is preserved even when old KV blocks are evicted.
- Block-table rows are rewritten consistently on scheduler and worker sides.
- Stop conditions and `max_tokens` use full generated-token counts, not visible
  KV counts.

### Async materialization

- A pending job leases source blocks and reserves target blocks.
- Overlap mode continues decoding with the old raw layout until commit.
- Barrier mode blocks the request until job success/failure.
- Failed jobs release target blocks and keep the raw layout valid.
- Stale jobs cannot commit after a request abort, preemption reset, or
  incompatible layout epoch change.

### Plugin safety

- Plugins register policies/producers by name.
- Unknown policy/producer names fail during request validation.
- Producers cannot mutate global block-pool state directly.
- Producer exceptions become failed materialization results with clear errors.

### Observability

- Every layout commit and materialization job has enough trace data to compute
  latency, lag tokens, retained tokens, evicted tokens, and bytes saved.

## Test plan

### Unit tests

- `VirtualBlockTable` segment ordering, overlap rejection, and visible-token
  accounting.
- `CachePolicy` built-ins: no-op, sliding tail, periodic truncation.
- block-granular rounding behavior.
- layout epoch rejection for stale commits.
- source lease release on success, failure, cancellation, and request free.
- block-table row replacement with multiple KV-cache groups.

### Scheduler tests

- immediate retention after accepted tokens;
- overlap-mode job pending while request continues to schedule;
- barrier-mode request remains running but is skipped by per-request backpressure until materialization completes;
- backpressure stalls only affected requests;
- failed materialization leaves raw layout intact;
- aborted request cancels pending jobs and frees blocks.

### Worker/model-runner tests

- layout update replaces worker block-table rows;
- token lookup positions remain full-transcript positions;
- cache slot positions are compact;
- model position IDs remain logical original positions;
- stale epoch update is rejected.

### Integration tests

- tiny deterministic model, greedy decode, `policy="none"` matches baseline.
- tiny deterministic model, sliding-tail policy preserves output transcript while
  bounding KV blocks.
- dummy async producer sleeps then writes known target KV marker; overlap mode
  shows generation continues before commit.
- dummy producer failure path releases target blocks and emits a clear error.

### Performance checks

- no-op policy overhead is within noise for decode throughput.
- dynamic-layout requests do not introduce global synchronizations in normal
  polling.
- async producer can be rate-limited by backpressure.

## Proposed upstream PR sequence

### PR 0: RFC/design document

- Publish this design as an RFC or design doc.
- Link prior upstream RFCs and explain differences:
  - V1 target rather than V0;
  - async materialization and commit lifecycle;
  - plugin producers;
  - strict no-op fast path.

### PR 1: No-op virtual layout scaffolding

- Add data types for `VirtualBlockTable`, layout epoch, and no-op policy.
- Wire request config parsing behind an experimental flag.
- No behavior change for default requests.
- Add unit tests for layout data structures.

### PR 2: Physical/virtual split and worker row replacement

- Add block-table row replacement primitives.
- Split token lookup positions, cache slot positions, and model position IDs in
  the V1 GPU runner behind the no-op path.
- Prove no-op equivalence.

### PR 3: Immediate raw retention policies

- Add `prompt_sliding_tail` and `periodic_raw_truncation` as experimental
  built-in policies.
- Disable unsupported features with clear validation errors.
- Add scheduler/worker tests and tiny-model integration coverage.

### PR 4: Lease and transactional commit primitives

- Add source leases, invisible target block reservations, layout commits, and
  rollback paths.
- No custom producer yet; use core-only tests.

### PR 5: Async materialization framework with dummy producer

- Add `KVMaterializationJob`, worker dispatch, completion polling, barrier mode,
  overlap mode, and backpressure.
- Include a dummy test producer for CI.
- Keep API experimental.

### PR 6: Plugin registry for KV memory policies/producers

- Add a dedicated plugin registry or reuse `vllm.general_plugins` with a stable
  registration function.
- Document plugin authoring and process-loading constraints.

### Out-of-tree HyperKV plugin

- Implement `HyperKVPolicy` and `HyperKVProducer` in a separate package.
- Use the experimental API from PRs 4-6.
- Report latency/lag/retention metrics in generated artifacts.
- Keep HyperKV model/checkpoint-specific code outside vLLM core.

## Open questions

- Should upstream expose request-level `KVMemoryConfig` immediately, or keep the
  first API under `SamplingParams.extra_args` until the semantics settle?
- What is the minimum policy example upstream maintainers would accept: sliding
  tail, sink-plus-window, or periodic truncation?
- Should compact physical layout require block-aligned logical spans, or should
  vLLM eventually support partial-block copy/compaction?
- How should per-layer/per-head policies compose with current KV-cache groups?
- Should materialized KV segments be allowed to represent a logical source span
  with fewer physical tokens in all attention backends, or only in backends that
  explicitly support segment metadata?
- What validation should prevent quality-invalid combinations of model position
  modes and retained raw KV?
- How should prefix caching interact with dynamic layouts after the first
  fail-fast version?

## Recommended near-term implementation stance

Start conservative:

- block-granular only;
- original logical model positions only;
- prefix caching disabled for dynamic-layout requests;
- no speculative decoding;
- synchronous raw baselines first;
- async dummy producer before HyperKV;
- HyperKV out-of-tree until the core lifecycle is stable.

This gives us useful baselines quickly, keeps the upstream story clean, and
avoids baking HyperKV-specific assumptions into vLLM core.
