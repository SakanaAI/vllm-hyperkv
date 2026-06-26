# Project Definition

## Summary

`vllm-hyperkv` is a SakanaAI fork of `vllm-project/vllm` pinned to upstream tag `v0.22.0` for research and upstream-aligned development around dynamic KV-cache retention, compaction, and asynchronous KV materialization. The fork should keep generic vLLM abstractions separable from HyperKV-specific research code so that core pieces can be proposed upstream while HyperKV remains out-of-tree until the API stabilizes.

## Users

- Primary users:
  - SakanaAI researchers evaluating KV retention/compression methods for long reasoning traces.
  - vLLM maintainers/reviewers who may evaluate generic cache-policy and KV-layout abstractions.
  - Future plugin authors who need a safe extension point for custom KV memory policies or producers.
- User needs / jobs-to-be-done:
  - Run in-engine KV retention baselines without rewriting prompts outside vLLM.
  - Compare exact barrier semantics against overlapped async compression semantics.
  - Preserve vLLM serving correctness while making KV-cache layouts dynamic.
  - Keep the upstream-facing abstraction generic and documented.

## Goals

- Preserve upstream vLLM behavior by default.
- Add only clearly bounded experimental behavior behind explicit configuration.
- Keep allocation, block ownership, validation, and layout commits inside vLLM core.
- Allow custom policies/producers to be registered without direct mutation access to `KVCacheManager` internals.
- Record enough metrics and events to debug layout transitions and compare retention/compression policies.

## Non-goals

- Do not put HyperKV-specific model logic into upstream-facing vLLM core APIs.
- Do not support CPU fallback paths for CUDA KV-cache behavior in this research fork unless explicitly requested.
- Do not add compatibility shims or silent fallbacks that hide invalid dynamic-layout states.
- Do not edit user-owned planning files outside Conductor, especially unrelated TODO/planning notes.

## Key features (high level)

- vLLM V1 scheduler and KV-cache manager.
- PagedAttention-style block-managed KV cache.
- Plugin system based on Python entry points.
- Documentation under `docs/` with Material/MkDocs navigation.
- Conductor track docs under `.conductor/` for durable specs, plans, and resumes.

## Constraints

- Base branch: `hyperkv/v0.22.0` in `/home/rujikorn_sakana_ai/research/vllm-hyperkv`.
- Upstream base: vLLM tag `v0.22.0`.
- vLLM repo instructions require `uv` / `.venv` for Python commands and explicit verification before commits.
- GPU model execution or inference tests require cluster GPU scheduling outside lightweight docs-only checks.
- Dynamic KV-layout implementation should initially target decoder-only text generation on the V1 GPU runner.

## Quality bar

- Reliability: fail fast on unsupported feature combinations; attention must only read committed layouts; failed async jobs must leave the raw layout valid.
- Performance: no-op/default behavior should remain equivalent to upstream with negligible overhead; async materialization should avoid global CUDA synchronization in the normal decode loop.
- UX: errors should name the unsupported configuration or invalid transition; docs/specs should be self-contained enough for a future agent or reviewer to continue without chat history.

## Notes / references

- Design doc: `docs/design/async_dynamic_kv_layout.md`
- vLLM plugin docs: `docs/design/plugin_system.md`
- vLLM hybrid KV cache docs: `docs/design/hybrid_kv_cache_manager.md`
- vLLM PagedAttention docs: `docs/design/paged_attention.md`
- vLLM NIXL lease docs: `docs/design/nixl_kv_cache_lease.md`
- Upstream sparse KV RFC: <https://github.com/vllm-project/vllm/issues/12254>
- Upstream cache policy draft PR: <https://github.com/vllm-project/vllm/pull/11928>
