# Track Resume: Async Dynamic KV Layout and Materialization

Track id: `async-dynamic-kv-layout-_20260626`

## Canonical docs

- Spec: [./spec.md](./spec.md)
- Plan: [./plan.md](./plan.md)
- Metadata: [./metadata.json](./metadata.json)
- Design doc: [`../../../docs/design/async_dynamic_kv_layout.md`](../../../docs/design/async_dynamic_kv_layout.md)

## Current state

A Conductor track has been created for the async dynamic KV-layout work. The project context docs have been initialized under `.conductor/`, and `spec.md` contains a full draft behavior contract for the implementation. The implementation plan is intentionally pending until Tan approves or revises the spec.

No runtime code implementation has started in this track.

## Active phase / task

- Phase: Spec approval
- Task: Review `.conductor/tracks/async-dynamic-kv-layout-_20260626/spec.md` and decide whether the acceptance criteria, expected behaviors, scenario examples, constraints, and open questions are correct.

## Last completed step

- Created the Conductor scaffold and track.
- Wrote project context docs:
  - `.conductor/project.md`
  - `.conductor/project-guidelines.md`
  - `.conductor/tech-stack.md`
  - `.conductor/workflow.md`
- Wrote the draft track spec at `.conductor/tracks/async-dynamic-kv-layout-_20260626/spec.md`.

## Progress log

- 2026-06-26 21:43 JST — Created Conductor project scaffold and track `async-dynamic-kv-layout-_20260626`; drafted the behavior spec corresponding to `docs/design/async_dynamic_kv_layout.md`; left the implementation plan pending spec approval.

## Accepted behaviors currently in scope

Draft behaviors pending approval:

- default vLLM behavior remains unchanged when dynamic KV is disabled;
- unsupported dynamic-layout feature combinations fail early;
- `prompt_sliding_tail` retains prompt anchors plus generated tail blocks;
- `periodic_raw_truncation` commits only at trigger boundaries;
- async overlap mode continues decode against raw KV until commit and records lag;
- async barrier mode blocks only the affected request;
- failed/cancelled producers leave raw layout valid and clean up resources;
- stale job results cannot commit;
- plugins register constrained policies/producers without cache-manager mutation access;
- backpressure prevents unbounded overlap lag.

## Decisions / non-goals

- Core vLLM owns validation, allocation, leases, block-table rewrites, commit, rollback, and cleanup.
- Plugins return typed plans/jobs/results and receive constrained views only.
- HyperKV-specific code stays out of core vLLM.
- First implementation is block-granular, decoder-only text, V1 GPU runner, original logical model positions, no prefix caching, no speculative decoding, no pipeline parallelism, no prompt logprobs, and no multimodal prompt embeddings.
- Plan drafting and implementation are blocked until the spec is approved or revised.

## Deviations from approved spec/plan

- None. The spec is still a draft and no plan has been approved.

## Blockers / risks

- Spec approval is required before implementation planning.
- The spec includes open questions with proposed defaults:
  - request-facing configuration surface;
  - built-in upstreamable example policy;
  - partial-block handling;
  - plugin entry point group;
  - required materialization failure policy.

## Latest review outcome

- Status: not reviewed
- Findings / fixes: none

## Setup / prerequisites

- Working directory: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`
- Branch: `hyperkv/v0.22.0`
- Use `uv` / `.venv` for Python commands per `AGENTS.md`.
- GPU-dependent runtime tests require Slurm scheduling.

## Where to pick up (next steps)

1. Read `.conductor/tracks/async-dynamic-kv-layout-_20260626/spec.md`.
2. Ask Tan to approve the spec or request changes to acceptance criteria, scenarios, or open-question defaults.
3. After approval, draft `.conductor/tracks/async-dynamic-kv-layout-_20260626/plan.md` from the approved spec.

## Verification commands

From repo root:

- `git status --short --branch`
- `git diff --check`
- `bash "$PI_VAULT_ROOT/.pi/skills/conductor/scripts/status.sh" --root /home/rujikorn_sakana_ai/research/vllm-hyperkv` if `PI_VAULT_ROOT` is available, or run the same conductor status script through the pi skill runner.

## .lat-md drift checks

- Last run: not applicable; this vLLM checkout does not currently have a `.lat-md/` directory.
- Commands: none
- Notes: no lattice docs were edited or created.
