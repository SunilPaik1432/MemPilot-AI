# MemPilot-AI — Test Report (Phase 3 Hardened)

**Status:** PASS — **19/19 tests passed** (host: **10.424s** after Phase 4 optimization; offline Docker `mempilot-ai:0.1.0`: **15.252s**; `oracle_violations=0`, `leaked_blocks=0`).

## Commands Run
```powershell
python -m compileall -q mempilot tests
python -m unittest discover -s tests -v
python -m mempilot.cli verify
```

## Suites
- `tests/test_allocator_and_estimator.py` (5/5 OK): transactional rollback, OOM rollback, double-release guard, strict group retention ordering, SWA estimator cap & headroom.
- `tests/test_swa_prefix_cache.py` (4/4 OK): baseline vs. fine-grained partial tail, `NULL_BLOCK_ID` window padding, evicted interior block rejects stale partial hit, group isolation.
- `tests/test_simulation_and_properties.py` (4/4 OK): end-to-end comparison, starvation prevention via aging, cancellation cleanup (12/12, zero leaks), 25-seed randomized property checks.
- `tests/test_hardening.py` (6/6 OK):
  - Adaptive retention does not pin cold one-shot `FULL_ATTN` blocks
  - Oracle rejects corrupted free-block & cross-group ownership references
  - **50-seed randomized property test across all 5 policies** (caught and fixed real `seed=39` bug!)
  - **Stress tests at 100, 1,000, and 10,000 requests** (all OK, peak `tracemalloc` < 32 MB, zero violations, zero leaks)

## Critical Bug Caught & Fixed in Phase 3
- **Coordinated SWA trim bug (`seed=39`, `FINE_GRAINED`):** When one KV group matched a longer hit than `common = min(...)`, trimming `res.block_ids[:trimmed_blocks]` exposed `NULL_BLOCK_ID` (`-1`) padding inside the shorter active sliding window (`swa_0: missing/invalid physical block inside active window at idx=0: -1`).
- **Fix:** Re-validate and rebuild a group's window block run specifically at endpoint `common` inside `PrefixCacheCoordinator.find_coordinated_hit()` ([prefix_cache.py](file:///D:/Sunil-Resume-Projects/MemPilot-AI/mempilot/prefix_cache.py)). Re-running all 50 seeds passed with `oracle_violations=0`.

## Packaging, Optimization & Docker Verification (Phase 4)
- **Hotspot optimization:** `cProfile` identified per-token `blake2b.update` + `str.encode` in `_hash_tokens` as 57.1% of runtime. Replacing with canonical exact tuple key `(group_id, start_idx, tokens)` sped `10× fine_grained` from **1.186s → 0.094s (12.6×)** and full test suite from **34.485s → 10.424s (3.3×)** with zero correctness regression.
- `python -m compileall -q mempilot tests` passed.
- Offline Docker build (`docker build --pull=false -t mempilot-ai:0.1.0 .` using cached `python:3.12-slim-trixie`) and unprivileged run (`docker run --rm --network=none mempilot-ai:0.1.0`, user `mempilot`, uid `1000`): **19/19 tests passed in 15.252s**.

## Limitations
- Deterministic CPU simulator only; no GPU kernels, no real vLLM runtime integration, no upstream PR or Askable submission.
