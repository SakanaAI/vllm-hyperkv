# Project Workflow

## Guiding principles

1. **Default behavior stays upstream-compatible.** Experimental dynamic KV behavior must be opt-in and must not change normal vLLM requests.
2. **The approved Conductor spec is the behavior contract.** `spec.md` defines acceptance criteria, expected behaviors, and scenarios. Implementation must not outgrow it silently.
3. **The plan is the execution source of truth.** Work is tracked in `.conductor/tracks/<track_id>/plan.md` after the spec is approved.
4. **Core owns safety-critical state.** Block allocation, block ownership, layout commits, leases, rollback, and worker-visible block-table updates stay in vLLM core.
5. **Plugins are constrained.** Policies and producers may request work through typed contracts, but they must not directly mutate `KVCacheManager` or worker block tables.
6. **Tests prove behavior, not intent.** Every new/changed test should map to an approved scenario or acceptance criterion.
7. **Observability is part of correctness.** Async KV work must expose trigger position, commit position, latency, lag tokens, retained tokens, evicted tokens, and failure/cancel state.
8. **Prefer fail-fast errors over silent fallback.** Unsupported dynamic-layout feature combinations should raise explicit validation errors.
9. **Keep diffs reviewable.** Split docs, scaffolding, core primitives, policies, async runtime, and plugin support into small commits/PRs when implementation begins.
10. **No push by default.** Commit locally when appropriate; push only when Tan explicitly asks.

## Status markers

- `[ ]` not started
- `[~]` in progress
- `[x]` done

## Task lifecycle

For each implementation task in `plan.md`:

1. Read `resume.md` first.
2. Map the task to the approved scenarios in `spec.md`.
3. Confirm the task is fully specified. If not, return to spec/plan before coding.
4. Mark the active task `[~]` before starting.
5. Decide the proof method before changing code.
6. Write or update behavior-mapped tests first when feasible.
7. Implement the minimum code needed for the behavior slice.
8. Run targeted verification for the touched area.
9. Update `plan.md` Change evidence with touched paths and scenario mappings.
10. Mark completed tasks `[x]` and refresh `resume.md` before stopping.

## Verification expectations

Before marking a behavior-delivery task complete, verify:

- [ ] The implemented behavior matches the approved acceptance criteria and scenario examples.
- [ ] Automated tests for the touched area pass.
- [ ] Lint/typecheck/build checks pass when relevant and affordable.
- [ ] GPU-dependent behavior is either proven through a scheduled GPU job or explicitly deferred in the plan with a reason.
- [ ] Errors are actionable and boundary ownership remains explicit.
- [ ] Metrics/logging/events are sufficient for the approved observability requirements.
- [ ] Conductor `resume.md` and `plan.md` reflect the actual state.

## Coding style contract

- Use strict typed contracts at module and process boundaries.
- Validate external/request-level configuration before scheduling work.
- Keep hot-path overhead explicit and minimized.
- Avoid Python loops over tensors in CUDA/model-runtime paths unless a plan explicitly justifies them.
- Avoid CPU fallback branches for CUDA-only supported runtime paths unless Tan explicitly asks.
- Prefer clean, canonical state transitions over compatibility bridges or dual behavior.
- Add comments near subtle lifecycle invariants, especially around leases, epochs, and async commit safety.

## Review gate

After implementation is complete and before marking the track done:

- Review the diff against `spec.md` acceptance criteria and scenarios.
- Review the completed tasks and Change evidence in `plan.md`.
- Confirm every new/changed test maps to an approved behavior.
- Use the `codex-review` skill for a second-opinion review with `spec.md`, `plan.md`, `resume.md`, touched paths, and Change evidence.
- Fix straightforward findings and rerun targeted verification.
- Record the review outcome in `resume.md`.

## Track completion

Before marking a track complete:

- Ensure `spec.md`, `plan.md`, and `resume.md` reflect final reality.
- Best-effort sync `.conductor/project.md`, `.conductor/tech-stack.md`, and `.conductor/workflow.md` if project reality changed.
- Update relevant docs under `docs/` if behavior or public interfaces changed.
- Run final targeted verification and `git status --short --branch`.
- Update `.conductor/tracks.md` from `[~]` to `[x]` only after verification, review, and completion sync.
