# Upstream Contribution Package — `vllm-project/vllm#54661`

## 1. Verified Issue
- **Repository:** `vllm-project/vllm` (Apache 2.0)
- **Issue:** https://github.com/vllm-project/vllm/issues/54661 (`[RFC]: Per-KV-cache-group prefix-cache retention, with a hit-min exemption for hit-inert EAGLE sliding-window draft groups`)
- **Status at Verification:** **OPEN** (no open implementing PR found)
- **Pinned Upstream Base:** `1d6fc7f` (`fix/per-group-retention-54661` -> `79bff30`)
- **Patch File:** [vllm_54661_per_group_retention.patch](vllm_54661_per_group_retention.patch)

## 2. Technical Root Cause
1. `KVCacheCoordinator.__init__` (`vllm/v1/core/kv_cache_coordinator.py`) stores a single scalar `self.retention_interval = kv_cache_config.prefix_cache_retention_interval` and passes it unchanged to every `SingleTypeKVCacheManager` in `__init__`, `get_num_blocks_to_allocate`, and `cache_blocks`.
2. `KVCacheGroup` (`vllm/v1/kv_cache_interface.py`) did not carry `is_draft` from `KVCacheLayerConfig.is_draft` (unlike `kv_cache_planning.py` which already identifies windowed draft buckets via `is_draft`).
3. `HybridKVCacheCoordinator.find_longest_cache_hit` folds every attention group (including hit-inert draft sliding-window groups) into `curr_hit_length = _new_hit_length`. Thus, giving a draft SWA group sparse retention (`retention_interval = 0`) without exempting it from the reconciled hit `min` would truncate target full-attention hits whenever the draft tail is uncached or evicted.

## 3. Production Changes
- **`vllm/v1/kv_cache_interface.py`:** Add `is_draft: bool = False` on `KVCacheGroup` and propagate `all(lc.is_draft for lc in layer_configs.values())` in `KVCacheGroup.from_layers`.
- **`vllm/v1/core/kv_cache_coordinator.py`:**
  - Add `_is_hit_inert_draft_swa_group(group, alignment_tokens, dcp_world_size)` matching `group.is_draft`, `SlidingWindowManager`, `extra_retained_tokens == 0`, divisible alignment, and `need < alignment_tokens // effective_block_size`.
  - Add `self.retention_interval_by_group: tuple[int | None, ...]` on `KVCacheCoordinator` (defaulting to `(self.retention_interval,) * num_groups`) and index it at `create_single_type_manager`, `MambaManager.get_num_blocks_to_allocate`, and `cache_blocks`.
  - In `HybridKVCacheCoordinator`, resolve `retention_interval_by_group[i] = 0` for hit-inert draft SWA groups (when at least one non-inert attention group remains), skip them during the fixed-point `min` convergence loop, and evaluate them at converged `hit_length` (reusing their retained tail if `inert_hit_len == hit_length`, or returning `[]` to allocate a fresh window).
- **`tests/v1/core/test_prefix_caching.py`:** Add `test_hit_inert_draft_swa_per_group_retention_and_hit_min_exemption` and `test_non_draft_swa_group_preserves_dense_retention_and_hit_min`.

## 4. Before-and-After & CI Evidence
- **Before (`1d6fc7f`):** `KVCacheCoordinator` lacks `retention_interval_by_group` and `_hit_inert_group_ids`; draft SWA groups cache every intermediate boundary block (`idx 3, 7`) and choke target hits on draft eviction.
- **After (`79bff30`, GitHub Actions run [`51243033391`](https://github.com/SunilPaik1432/MemPilot-AI/actions/runs/51243033391)):**
  - `vllm-upstream-check` (`ubuntu-latest`, official `vllm` CPU wheel + patched `vllm-src`): **22 passed** (`20` existing upstream retention tests + `2` new `#54661` regression tests).
  - Verified intermediate draft boundaries (`idx 3 @ 32 tok`, `idx 7 @ 64 tok`) are skipped (`is None`), target full-attention prefix hits survive draft tail eviction (`num_hit1 > 0`, `computed1.blocks[1] == []`), and non-draft SWA target groups retain `(None, None)` behavior.

## 5. Compatibility
- `KVCacheGroup.is_draft` defaults to `False`, preserving 100% backward compatibility for existing callers and non-draft SWA target models.
- `KVCacheCoordinator.retention_interval` scalar attribute is preserved for existing callers/tests.

## 6. Proposed Upstream PR Title & Description
- **Title:** `[Core][Prefix Caching] Per-group retention & hit-min exemption for hit-inert draft SWA (#54661)`
- **Reproduction Commands (Linux CPU):**
```bash
git clone --depth 1 https://github.com/vllm-project/vllm.git vllm-src
git -C vllm-src checkout 1d6fc7f
git -C vllm-src apply patches/vllm_54661_per_group_retention.patch
pip install pytest vllm --extra-index-url https://wheels.vllm.ai/nightly/cpu
PYTHONPATH=vllm-src python -m pytest -q --noconftest vllm-src/tests/v1/core/test_prefix_caching.py -k "retention_interval or hit_inert_draft_swa or non_draft_swa_group"
```
