# MemPilot-AI — Upstream vLLM Mapping (`#53786` & `#54661`)

## Verified Upstream Status
- `mistralai/mistral-inference`: archived read-only June 16, 2026 (recommends vLLM).
- `vllm-project/vllm#53786` (`[Feature][KV cache] Support fine-grained prefix hits for sliding-window groups`): **Open** (`https://github.com/vllm-project/vllm/issues/53786`).
- `vllm-project/vllm#54661` (`[RFC]: Per-KV-cache-group prefix-cache retention...`): **Open** (`https://github.com/vllm-project/vllm/issues/54661`).

## Concept-to-Upstream File Mapping
| MemPilot-AI Component | Upstream vLLM v1 Path / Symbol | Notes |
| :--- | :--- | :--- |
| `GroupPrefixIndex.fine_grained` | `vllm/v1/core/single_type_kv_cache_manager.py` — `SlidingWindowManager.supports_fine_grained_hash_lookup` | Enables coordinator sub-block lookup (`--prefix-match-unit`) when `alignment_tokens < block_size`. |
| `GroupPrefixIndex.register_blocks` (sub-block checkpoints) | `BlockPool.cache_partial_block()` | Registers fine-grained endpoints referencing existing physical blocks without duplicating allocation. |
| `GroupPrefixIndex._collect_validated_window_blocks` | `SlidingWindowManager.find_longest_cache_hit()` | Must preserve logical indices with `NULL_BLOCK_ID` padding before window start and reject endpoints if any interior block was evicted. |
| `PrefixCacheCoordinator.find_coordinated_hit` (rebuild at `common`) | `vllm/v1/core/kv_cache_coordinator.py` | **Key lesson from MemPilot `seed=39`:** when trimming a group's hit down to a shorter coordinated boundary `common`, rebuild/revalidate the SWA block run at `common` rather than blindly slicing `block_ids`. |
| `AdaptiveRetentionEviction` / `GroupRetentionEviction` | `BlockPool` eviction queue / `#54661` RFC | Keep optional & secondary: strict pinning of cold one-shot `FULL_ATTN` blocks increased churn (`105 → 114`) with 0% hit gain in simulation. |
| `CorrectnessOracle` + property tests | `tests/v1/core/test_prefix_caching.py` | Add targeted white-box tests for: (a) interior-block eviction with surviving partial endpoint, (b) coordinated hit shorter than SWA hit exposing `NULL_BLOCK_ID` padding. |

## Patch Candidate Decision
- **#53786:** Already has an open upstream PR (`vllm-project/vllm#67547`), so no duplicate PR patch emitted.
- **#54661 (Primary Upstream Contribution):** Implemented cleanly on branch `fix/per-group-retention-54661` (`79bff30` over `1d6fc7f`), exported to [patches/vllm_54661_per_group_retention.patch](patches/vllm_54661_per_group_retention.patch), and validated on Linux CPU CI (`51243033391`: **22 passed** in `vllm-src/tests/v1/core/test_prefix_caching.py`). Complete PR package in [patches/UPSTREAM_PR_54661.md](patches/UPSTREAM_PR_54661.md).

## Lightweight vLLM Integration Feasibility Assessment
- **Host Constraints:** Windows 11, Python 3.14.10, `~1.54 GB` free RAM, GTX 1650 `4 GB` VRAM (WDDM). Neither `vllm`, `torch`, nor `transformers` is installed.
- **Why Local vLLM Is Not Feasible Here:** Full vLLM installation pulls multi-GB PyTorch/CUDA wheels and targets Linux; even CPU-only `torch` + vLLM v1 unit tests exceed comfortable RAM headroom on this 1.54 GB-free Windows host.
- **Recommended Lightweight Path (on Linux/CI runner):** Shallow-clone `vllm-project/vllm` (`--depth 1`), install CPU `torch` + `pytest`, and run `pytest tests/v1/core/test_prefix_caching.py` in isolation (pure-Python/CPU KV-cache coordinator & SWA manager tests without loading GPU model weights). Until executed there, MemPilot-AI claims **only** local simulator + `OllamaBackend` (`qwen2.5:3b`) validation—never upstream vLLM integration.
