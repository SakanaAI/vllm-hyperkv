# Tech Stack

## Languages

- Python 3.10–3.14 supported by upstream vLLM metadata; local development should prefer Python 3.12 through `uv` when possible.
- C++/CUDA and custom kernels under `csrc/` for performance-critical runtime paths.
- Rust tooling is present for selected build components.
- Markdown/YAML for docs, MkDocs navigation, and Conductor artifacts.

## Frameworks / runtime

- vLLM V1 engine, scheduler, model runner, attention backends, and KV-cache manager.
- PyTorch CUDA runtime for model execution.
- MkDocs Material for documentation.
- Python entry points for plugin loading.

## Data storage

- KV cache is managed in GPU memory as paged/block-based allocations.
- Conductor state is stored as repo-native Markdown/JSON under `.conductor/`.
- Runtime experiment artifacts should live outside the repo unless explicitly added as source docs or tests.

## Tooling

- Package manager: `uv`; avoid bare `pip` or system `python3` for repo work.
- Formatter: Ruff formatter / upstream pre-commit hooks.
- Linter: Ruff and upstream pre-commit hooks.
- Test runner: `pytest` through `.venv/bin/python -m pytest` or `uv run pytest`, depending on the local environment and AGENTS guidance.
- Type checker: mypy via upstream pre-commit hook stages where relevant.
- GitHub interaction: `gh` CLI.

## CI / build

- Upstream vLLM uses pre-commit, pytest, build scripts, and CI matrices for GPU/runtime coverage.
- Lightweight docs-only changes can be checked with `git diff --check` and targeted link inspection.
- Runtime/model changes require targeted unit tests and, where GPU execution is needed, cluster jobs such as `srun --partition=a3 --time=1-00:00:00 --gpus=1 ...`.

## Observability

- Logging: use vLLM's existing logging utilities and explicit actionable error messages.
- Metrics: dynamic KV work should add request/job/layout metrics sufficient to compute retained tokens, evicted tokens, materialized tokens, latency, and compression lag.
- Traceability: Conductor `spec.md`, `plan.md`, and `resume.md` should map implementation work back to approved behaviors and scenario proofs.

## Environment / deployment

- Primary working checkout: `/home/rujikorn_sakana_ai/research/vllm-hyperkv`.
- Primary branch: `hyperkv/v0.22.0`.
- Fork remote: `https://github.com/SakanaAI/vllm-hyperkv.git`.
- Upstream remote: `https://github.com/vllm-project/vllm.git` with push disabled.
- GPU-dependent verification should run through Slurm on the configured cluster.

## Conventions

- Naming:
  - Upstream-facing names should be generic: `CachePolicy`, `VirtualBlockTable`, `PhysicalBlockTable`, `KVMaterializationJob`, `KVLayoutUpdate`.
  - Keep `HyperKV` out of vLLM core API names.
- Project layout:
  - Runtime code under `vllm/`.
  - Tests under `tests/`.
  - User/developer docs under `docs/`.
  - Conductor workflow artifacts under `.conductor/`.
- Boundary rule:
  - Core vLLM owns allocation, validation, block-table rewrites, source leases, rollback, and failure cleanup.
  - Policies/producers return typed plans, intents, jobs, and results; they do not mutate global cache state directly.
