# Project Tracks

This file tracks major units of work (**tracks**). Each track has its own folder under `.conductor/tracks/` with:
- `spec.md` (approved requirements + behavior contract)
- `plan.md` (phases/tasks checklist)
- `resume.md` (read first when resuming / compacting)
- `metadata.json`

By default, a track should not move into implementation until both `spec.md` and `plan.md` are approved. Skip that only when Tan explicitly asks to skip approval.

A track is not complete until it passes implementation, verification, review, and completion sync.

Keep the checkbox status updated continuously:
- `[ ]` new / not started
- `[~]` active (planning, implementation, review fixups)
- `[x]` done (only after verification + completion sync)

## Track entry format

Append one section per track, separated by `---`.

Example (kept uppercase here so simple status parsers do not count the example as a real track entry):

```markdown
---

- [ ] **TRACK: Add dark mode toggle**
  *Link: [./tracks/add-dark-mode-toggle_20260216/](./tracks/add-dark-mode-toggle_20260216/)*
```

---

- [x] **Track: Async dynamic KV layout and materialization**
  *Link: [./tracks/async-dynamic-kv-layout-_20260626/](./tracks/async-dynamic-kv-layout-_20260626/)*

---

- [~] **Track: synchronous HyperKV materialization**
  *Link: [./tracks/synchronous-hyperkv-mate_20260630/](./tracks/synchronous-hyperkv-mate_20260630/)*
