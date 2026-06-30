# Track Resume: Synchronous HyperKV Materialization for vLLM Generation

Track id: `synchronous-hyperkv-mate_20260630`

## Canonical docs

- Spec: [./spec.md](./spec.md)
- Plan: [./plan.md](./plan.md)
- Metadata: [./metadata.json](./metadata.json)
- Evidence (optional): [./evidence/](./evidence/)
- Phase-1 dependency: [../async-dynamic-kv-layout-_20260626/](../async-dynamic-kv-layout-_20260626/)

## Current state

A draft phase-2 behavior spec has been written. It defines synchronous/barrier HyperKV materialization for vLLM generation/eval, explicitly excluding reasoning data generation and compression-generation overlap. The spec incorporates the core/plugin design decision that `KVMaterializationJob`, intents, results, visible segments, allocation, source leases, target reservations, worker transport, and layout commit/rollback are core-owned contracts, while HyperKV-specific policy/checkpoint/materializer logic remains out-of-tree/plugin-owned.

The spec is not approved yet. Implementation and detailed planning should not begin until Tan resolves the open design questions in `spec.md`.

## Active phase / task

- Phase: spec drafting / design approval.
- Task: discuss open decisions, especially compressed positioning scope and the first HyperKV eval integration path.

## Last completed step

- Created this Conductor track using the conductor new-track helper.
- Replaced the template `spec.md` with a self-contained draft for synchronous HyperKV materialization.
- Updated this `resume.md` so a future session can resume without chat history.

## Progress log

- 2026-06-30: Created track `synchronous-hyperkv-mate_20260630` for phase-2 synchronous HyperKV materialization.
- 2026-06-30: Drafted `spec.md` with generic worker-side materializer design, scheduler-to-worker command/result plumbing, safe target-block writer/view requirements, HyperKV plugin boundaries, reasoning-aware policy requirements, compressed-positioning options, eval scope, evidence plan, risks, and open design questions.

## Accepted behaviors currently in scope

Pending approval. Draft scenarios in `spec.md` cover:

1. Worker materializer command reaches the owning worker.
2. Fake worker materializer proves transport and commit.
3. Bad target tensor shape fails safely.
4. Real HyperKV materializer compresses one block-aligned chunk.
5. Reasoning marker stops compression.
6. Per-request barrier does not globally stall independent requests.
7. Plugin cannot mutate core cache state directly.
8. Compressed timeline keeps transcript and model positions separate, if approved.
9. Unsupported HyperKV checkpoint fails before cache mutation.
10. Eval smoke writes comparable artifacts.

## Decisions / non-goals

Drafted decisions awaiting approval:

- Data generation is out of scope for this track.
- Compression-generation overlap is out of scope; use barrier/synchronous materialization first.
- Core owns cache safety and transport; plugins own method-specific policy/materializer logic.
- Add a generic worker-side materializer interface rather than HyperKV-specific core APIs.
- Keep signal-driven eviction hooks as design space unless Tan asks to implement them now.
- Runtime remains CUDA-only, V1 GPU runner, decoder-only text, full-attention KV cache.

## Deviations from approved spec/plan

None. No approved phase-2 spec/plan exists yet.

## Blockers / risks

- Compressed positioning is the largest open design decision. Supporting it in phase 2 requires explicit dynamic model-position timelines and worker/model-runner changes beyond phase-1 logical-position support.
- Real HyperKV materialization cannot proceed cleanly until the worker materializer API and target-block writer/view contract are approved.
- Eval comparability depends on matching RCM position modes, block/chunk alignment, and reasoning-marker handling.

## Latest review outcome

- Status: no review run yet.
- Findings / fixes: none.

## Setup / prerequisites

- Work from repo root: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`.
- Branch: `hyperkv/v0.22.0`.
- Use Slurm/H100 for GPU runtime tests.
- Use `.venv/bin/python` in this vLLM fork unless the environment is deliberately changed; avoid plain `uv run` here because earlier editable vLLM setup triggered heavy CUDA compilation.

## Where to pick up (next steps)

1. Ask Tan to resolve the open questions in `spec.md`, especially compressed positioning scope, first HyperKV checkpoint family, source-span alignment, failure policy, and eval integration path.
2. After spec approval, replace the scaffold `plan.md` with a concrete implementation plan that maps tasks to approved scenarios.
3. Do not implement code until the spec and plan are approved.

## Verification commands

No code changed yet. For the current docs/spec draft:

- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && git diff --check`
- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && git diff -- .conductor/tracks/synchronous-hyperkv-mate_20260630/spec.md .conductor/tracks/synchronous-hyperkv-mate_20260630/resume.md`

## .lat-md drift checks

- Last run: not applicable for this docs-only phase-2 spec draft.
