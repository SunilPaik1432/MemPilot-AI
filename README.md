# MemPilot-AI

Deterministic, stdlib-first Python engine for **fine-grained Sliding-Window Attention (SWA) prefix caching**, per-group KV-cache retention, fair scheduling, and pluggable local inference integration, inspired by verified open issues in `vllm-project/vllm` (`#53786`, related RFC `#54661`).

> **Scope & Attribution Note:** MemPilot-AI is a standalone Python KV-cache simulator + local `OllamaBackend` integration. It does **not** claim upstream vLLM runtime integration or GPU kernel benchmarks. In local Ollama benchmarks, prefill/latency savings come from Ollama's native KV prefix reuse; MemPilot contributes deterministic KV-cache admission, scheduling, invariant checking, and fault recovery.

## Architecture
- [config.py](mempilot/config.py) — KV-cache groups (`FULL_ATTN`, `SLIDING_WINDOW`, `HIT_INERT_DRAFT`), policy modes, pool configs.
- [estimator.py](mempilot/estimator.py) — Window-capped memory estimation & admission control with headroom.
- [allocator.py](mempilot/allocator.py) — Paged block pool, reference counting, copy-on-write (`cow_clone_block`), `compact_free_list`, atomic transactional alloc/rollback.
- [eviction.py](mempilot/eviction.py) — `UniformLRUEviction`, strict `GroupRetentionEviction` (`#54661`), and `AdaptiveRetentionEviction`.
- [prefix_cache.py](mempilot/prefix_cache.py) — Baseline block-aligned cache vs. fine-grained SWA sub-block matching with interior-block revalidation, coordinated rebuild-at-`common` (`#53786`), and `HIT_INERT_DRAFT` cache exemption (`#54661`).
- [oracle.py](mempilot/oracle.py) — Independent correctness oracle validating live block ownership, `NULL_BLOCK_ID` padding, and exact token slices.
- [scheduler.py](mempilot/scheduler.py) — Budget-aware fair scheduling with DRR deficit tracking, aging (starvation prevention), and backpressure.
- [backend.py](mempilot/backend.py) — Pluggable `InferenceBackend` (`MockBackend`, `OllamaBackend`, `OpenAICompatibleBackend`) and thread-safe `ResilientBackendExecutor` (bounded retries, backoff, circuit breaker, fallback).
- [simulator.py](mempilot/simulator.py), [benchmarks.py](mempilot/benchmarks.py), [cli.py](mempilot/cli.py) — Seeded event-driven simulator, 8-workload multi-seed ablation, and CLI (`sim`, `bench`, `verify`, `backend`, `real-bench`).

## Reproducible Setup & Commands
Requires Python 3.11+ (tested on Python 3.14.10) and `pytest` for test execution (zero third-party runtime dependencies).
```powershell
python -m compileall -q mempilot tests
python -m pytest -v
python -m mempilot.cli verify
python -m mempilot.cli bench --seed 42
python -m mempilot.cli backend --kind mock --prompt "hello"
python -m mempilot.cli sim --policy fine_grained --backend mock
```
With a local Ollama daemon running and `qwen2.5:3b` installed:
```powershell
python -m mempilot.cli real-bench --model qwen2.5:3b --max-tokens 16 --seeds 1 7 42 --per-seed 12
```

## Measured Results
See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [TEST_REPORT.md](TEST_REPORT.md):
- **30/30 tests pass in 11.77s** (allocator/estimator, SWA prefix cache, 50-seed property tests, 100/1k/10k stress tests, concurrent `ResilientBackendExecutor`, cancellation under memory pressure, DRR fairness, OOM recovery, CoW cloning; `oracle_violations=0`, `leaked_blocks=0`).
- **Hybrid Eviction Fix (`hybrid_draft_pressure`, `seed=42`):** Exempting `HIT_INERT_DRAFT` from prefix-cache registration under retention/adaptive modes reduced evictions from **105 → 43 (-59.0% vs. `fine_grained`, -24.6% vs. `baseline` 57)** with `draft_evictions=0` and `24.85%` hit rate.
- **Controlled 3-Way Ollama Benchmark (`qwen2.5:3b`, 36 req/mode, randomized order):**
  - `baseline_unshared`: `36/36` correct, `p50/p95 wall=547.41 / 1670.88 ms`, `p50 prompt_eval=472.85 ms`, `p50/p95 decode=85.62 / 89.07 tok/s`.
  - `ollama_native_shared`: `36/36` correct, `p50/p95 wall=198.05 / 251.64 ms` (**-63.8% p50**), `p50 prompt_eval=96.26 ms` (**-79.6% p50**).
  - `mempilot_coordinated`: `36/36` correct, `p50/p95 wall=198.93 / 753.48 ms` (focused 12-req rerun: `204.62 / 253.31 ms`, `sim_avg_wall_ms=3.09 ms`, `process_rss_mb=31.14 MB`, `sim_oracle_violations=0`, `sim_leaked_blocks=0`).

## Limitations & CI
- Local host (`1.54 GB` free RAM, 4 GB GTX 1650 WDDM) cannot install/run `vllm`/`torch`; see [UPSTREAM_MAPPING.md](UPSTREAM_MAPPING.md) for lightweight Linux CI feasibility.
- [.github/workflows/ci.yml](.github/workflows/ci.yml) provides `mempilot-unit` on `ubuntu-latest` plus an optional `workflow_dispatch` `vllm-upstream-check` job (`tests/v1/core/test_prefix_caching.py`).

## License & Contribution Route
- **License:** Apache 2.0 (matching `vllm-project/vllm`).
- **Contribution route:** Validate against live `vllm-project/vllm` (`tests/v1/core/test_prefix_caching.py`) before opening any PR referencing `#53786`.
