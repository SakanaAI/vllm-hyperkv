# Track Resume: Synchronous HyperKV Materialization for vLLM Generation

Track id: `synchronous-hyperkv-mate_20260630`

## Canonical docs

- Spec: [./spec.md](./spec.md)
- Plan: [./plan.md](./plan.md)
- Metadata: [./metadata.json](./metadata.json)
- Evidence (optional): [./evidence/](./evidence/)
- Phase-1 dependency: [../async-dynamic-kv-layout-_20260626/](../async-dynamic-kv-layout-_20260626/)

## Current state

The phase-2 behavior spec has been updated with Tan-approved design decisions and the implementation plan has been drafted. No implementation code has started. The plan still requires explicit approval before coding.

The feature scope is synchronous/barrier HyperKV materialization for vLLM generation/eval, not data generation. HyperKV remains out-of-tree as an RCM plugin. vLLM core owns generic worker materialization infrastructure, source leases, target reservations, worker transport, target-block writer safety, and layout commit/rollback.

## Active phase / task

- Phase: plan approval.
- Task: wait for Tan to approve or revise `plan.md`.

## Last completed step

- Updated `spec.md` with approved decisions:
  - original live-text/model positions first;
  - design for future compressed live-text timeline without implementing it now;
  - support both HyperKV cache logical size modes (`compressed`, `original`);
  - blockwise causal-token HyperKV first;
  - delay compression until block-aligned source spans;
  - in-process worker-local materializer executor;
  - fail-fast materialization failures;
  - standalone smoke before RCM eval backend;
  - batch requests functional, no global barrier;
  - VRAM/reusable-KV and token/sec metrics;
  - HyperKV lives under an RCM plugin, not vLLM core.
- Replaced scaffold `plan.md` with a concrete multi-repo implementation plan.

## Progress log

- 2026-06-30: Created track `synchronous-hyperkv-mate_20260630` for phase-2 synchronous HyperKV materialization.
- 2026-06-30: Drafted `spec.md` with generic worker-side materializer design, scheduler-to-worker command/result plumbing, safe target-block writer/view requirements, HyperKV plugin boundaries, reasoning-aware policy requirements, compressed-positioning options, eval scope, evidence plan, risks, and open design questions.
- 2026-06-30: Incorporated Tan-approved design answers and wrote `plan.md` for vLLM core + RCM plugin/eval implementation.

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

None. Implementation has not started.

## Blockers / risks

- Plan approval is required before coding.
- Worker-local background materialization must avoid pretending to support batch progress if PyTorch/CUDA execution forces worker-global stalls. If implementation evidence shows unavoidable global stalls, stop for design review.
- Real HyperKV checkpoint compatibility may require auditing whether modulator/context-encoder loading can avoid a second full base model copy.

## Latest review outcome

- Status: no review run yet.
- Findings / fixes: none.

## Setup / prerequisites

- vLLM repo root: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`.
- vLLM branch: `hyperkv/v0.22.0`.
- RCM repo root: `/home/rujikorn_sakana_ai/research/reasoning-compression-machine`.
- Use Slurm/H100 for GPU runtime tests.
- Use `.venv/bin/python` in the vLLM fork unless the environment is deliberately changed; avoid plain `uv run` there because earlier editable vLLM setup triggered heavy CUDA compilation.
- Use `uv run` in RCM per its `AGENTS.md`.

## Where to pick up (next steps)

1. Ask Tan to approve or revise `plan.md`.
2. After approval, begin Phase 0 audits in `plan.md`, starting with worker result transport in vLLM and HyperKV modulator load boundaries in RCM.
3. Mark the active plan task `[~]` before implementation starts and maintain Change evidence continuously.

## Verification commands

Docs-only verification for current state:

- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && git diff --check`
- `cd /home/rujikorn_sakana_ai/research/vllm-hyperkv && git diff -- .conductor/tracks/synchronous-hyperkv-mate_20260630/spec.md .conductor/tracks/synchronous-hyperkv-mate_20260630/plan.md .conductor/tracks/synchronous-hyperkv-mate_20260630/resume.md`

Implementation verification is listed in `plan.md` Phase 7.

## .lat-md drift checks

- Last run: not applicable for this docs-only plan/spec update.
- Future RCM plugin/eval implementation should update `.lat-md/` docs if new modules or eval entrypoints are added.
