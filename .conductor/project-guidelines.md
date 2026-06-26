# Project Guidelines

## Upstream-facing design

- Use generic names and concepts in vLLM core. Core APIs should describe dynamic KV layout, cache policy, virtual/physical block tables, leases, materialization, and transactional commits.
- Keep research-specific names such as HyperKV in out-of-tree packages, docs sections that explicitly describe the research endpoint, or examples that are clearly non-core.
- Preserve upstream vLLM behavior by default. Experimental behavior should require explicit configuration and should fail closed when unsupported.

## Runtime safety

- Attention kernels may read only committed KV layouts.
- Async materialization must keep old raw KV visible until the new target KV is fully written and committed at a scheduler boundary.
- Source blocks used by background jobs must be leased and cannot be freed/reused until success, failure, cancellation, or request cleanup.
- Failed materialization must release target blocks and leave the raw layout valid unless a policy explicitly marks the request failed.

## Research comparability

- Preserve exact accounting for trigger token index, commit token index, materialization latency, compression lag tokens, retained tokens, evicted tokens, and bytes saved.
- Keep barrier mode and overlap mode semantically distinct:
  - barrier mode blocks decode until materialization commits or fails;
  - overlap mode continues decoding against the old raw layout until commit.
- Do not silently fallback to unbounded raw KV in a way that makes metrics misleading.

## Implementation boundaries

- `KVCacheManager`/core helpers own allocation, leases, layout validation, block-table rewrites, and rollback.
- Scheduler owns request state transitions and decides when committed layout updates become visible.
- Worker/model runner applies committed layout updates before building attention metadata and dispatches producer jobs without deciding visibility.
- Plugins return typed plans/jobs/results and receive constrained source/target KV views only.

## Documentation expectations

- Keep design docs and Conductor specs self-contained.
- Link stable repo paths and upstream RFCs/PRs instead of relying on chat history.
- Record restrictions and fail-fast behavior explicitly.
- If a subtle async or layout invariant prevents a correctness bug, document it near the relevant code when implementation begins.
