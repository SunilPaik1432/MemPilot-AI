# MemPilot-AI — Test Report (Phase 6/7 Hardened)

**Status:** PASS — **30/30 pytest tests passed in 11.77s** (`oracle_violations=0`, `leaked_blocks=0`); real Ollama `qwen2.5:3b` `real-bench` passed.
*(Prior Phase 4 snapshot: offline Docker `mempilot-ai:0.1.0` passed 19/19 tests in 15.252s.)*

## Commands Run
```powershell
python -m compileall -q mempilot tests
python -m pytest -v
python -m mempilot.cli bench --seed 42
python -m mempilot.cli real-bench --model qwen2.5:3b --max-tokens 16 --seeds 1 7 42 --per-seed 12
```

## Suites
- `tests/test_allocator_and_estimator.py` (5/5 OK): transactional rollback, OOM rollback, double-release guard, strict group retention ordering, SWA estimator cap & headroom.
- `tests/test_backend_and_recovery.py` (11/11 OK):
  - `MockBackend` + `KVSimulator` end-to-end prefill & latency savings
  - Transient backend failure recovery via bounded retries (`retries=2`, `leaked_blocks=0`)
  - Permanent backend failure cleanup (`failed_requests=1`, `leaked_blocks=0`, `assert_invariants()`)
  - Circuit breaker open + fallback routing
  - Local HTTP socket round-trip for `OllamaBackend` & `OpenAICompatibleBackend` against `ThreadingHTTPServer` stub + unreachable-port handling
  - `cow_clone_block` (refcount=2 copy-on-write, refcount=1 in-place) & `compact_free_list`
  - Thread-safe concurrent `ResilientBackendExecutor` (`ThreadPoolExecutor(max_workers=4)`, 16 calls)
  - Cancellation under memory pressure (`total_blocks=40`, `leaked_blocks=0`)
  - Multi-tenant DRR + aging fairness (low-priority tenant completes without starvation)
  - Hybrid `HIT_INERT_DRAFT` exemption reduces evictions (`105 → 43`) without losing hits
  - OOM rollback & retry exhaustion preserves pool invariants (`leaked_blocks=0`)
- `tests/test_swa_prefix_cache.py` (4/4 OK): baseline vs. fine-grained partial tail, `NULL_BLOCK_ID` window padding, evicted interior block rejects stale partial hit, group isolation.
- `tests/test_simulation_and_properties.py` (4/4 OK): end-to-end comparison, starvation prevention via aging, cancellation cleanup (12/12, zero leaks), 25-seed randomized property checks.
- `tests/test_hardening.py` (6/6 OK): adaptive retention, oracle corruption rejection, 50-seed property test across all 5 policies, 100/1k/10k request stress tests.

## Critical Bug Caught & Fixed in Phase 3
- **Coordinated SWA trim bug (`seed=39`, `FINE_GRAINED`):** When one KV group matched a longer hit than `common = min(...)`, trimming `res.block_ids[:trimmed_blocks]` exposed `NULL_BLOCK_ID` (`-1`) padding inside the shorter active sliding window (`swa_0: missing/invalid physical block inside active window at idx=0: -1`).
- **Fix:** Re-validate and rebuild a group's window block run specifically at endpoint `common` inside `PrefixCacheCoordinator.find_coordinated_hit()` ([prefix_cache.py](file:///D:/Sunil-Resume-Projects/MemPilot-AI/mempilot/prefix_cache.py)). Re-running all 50 seeds passed with `oracle_violations=0`.

## Packaging, Optimization & Docker Verification (Phase 4)
- **Hotspot optimization:** `cProfile` identified per-token `blake2b.update` + `str.encode` in `_hash_tokens` as 57.1% of runtime. Replacing with canonical exact tuple key `(group_id, start_idx, tokens)` sped `10× fine_grained` from **1.186s → 0.094s (12.6×)** and full test suite from **34.485s → 10.424s (3.3×)** with zero correctness regression.
- `python -m compileall -q mempilot tests` passed.
- Offline Docker build (`docker build --pull=false -t mempilot-ai:0.1.0 .` using cached `python:3.12-slim-trixie`) and unprivileged run (`docker run --rm --network=none mempilot-ai:0.1.0`, user `mempilot`, uid `1000`): **19/19 tests passed in 15.252s**.

## Limitations
- Deterministic CPU simulator only; no GPU kernels, no real vLLM runtime integration, no upstream PR or Askable submission.
