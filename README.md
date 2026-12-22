# MemPilot-AI

Deterministic, stdlib-only Python prototype for **fine-grained Sliding-Window Attention (SWA) prefix caching** and KV-cache memory management, inspired by verified open issues in `vllm-project/vllm` (`#53786`, related RFC `#54661`).

> **Scope note:** MemPilot-AI is a standalone CPU simulator prototype. It does **not** claim an upstream vLLM fix or GPU kernel benchmarks.

## Architecture
- `mempilot/config.py` — KV-cache groups (`FULL_ATTN`, `SLIDING_WINDOW`, `HIT_INERT_DRAFT`), policy modes, pool configs.
- `mempilot/estimator.py` — Window-capped memory estimation & admission control with headroom.
- `mempilot/allocator.py` — Paged block pool, reference counting, safe eviction, atomic transactional alloc/rollback.
- `mempilot/eviction.py` — `UniformLRUEviction`, strict `GroupRetentionEviction` (`#54661`), and `AdaptiveRetentionEviction`.
- `mempilot/prefix_cache.py` — Baseline block-aligned cache vs. fine-grained SWA sub-block matching with interior-block revalidation and coordinated rebuild-at-`common` (`#53786`).
- `mempilot/oracle.py` — Independent correctness oracle validating live block ownership, `NULL_BLOCK_ID` padding, and exact token slices.
- `mempilot/scheduler.py` — Budget-aware fair scheduling with aging (starvation prevention) and backpressure.
- `mempilot/simulator.py`, `mempilot/benchmarks.py`, `mempilot/cli.py` — Seeded event-driven simulator, 8-workload multi-seed ablation, and CLI.

## Reproduction Commands
```powershell
python -m unittest discover -s tests -v
python -m mempilot.cli verify
python -m mempilot.cli bench --seed 42
python -m compileall -q mempilot tests
```

### Offline Docker
```powershell
docker build --pull=false -t mempilot-ai:0.1.0 .
docker run --rm --network=none mempilot-ai:0.1.0
```

## Measured Results (CPU Simulator Only)
See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [TEST_REPORT.md](TEST_REPORT.md):
- **19/19 tests pass** (unit, integration, 50-seed randomized property tests, fault injection, 100 / 1,000 / 10,000-request stress tests; `oracle_violations=0`, `leaked_blocks=0`).
- **Multi-seed ablation (8 workloads × 5 seeds × 5 policies = 200 runs):**
  - `unaligned_shared_prefix`: hit rate **51.32% → 70.57%** (+19.25 pp), computed prefill **698 → 422 (-39.5%)**, peak blocks **32 → 22 (-31.2%)**.
  - `long_context`: **63.08% → 70.97%**, prefill **618 → 486 (-21.4%)**.
  - `duplicate_requests`: **73.33% → 82.50%**, prefill **256 → 168 (-34.4%)**.
  - `cancellation_burst`: **51.11% → 70.28%**, prefill **704 → 428 (-39.2%)**.
  - `low_memory_pressure`: **31.09% → 38.86%**, prefill **1064 → 944 (-11.3%)**.
  - `aligned_prefix`: identical (71.78%, zero regression).
- **Eviction accounting:** `baseline` frees trailing partial blocks immediately (`partials_at_end=0`), whereas `fine_grained` caches them (higher raw eviction count under tight pools). Strict retention (`#54661`) pinned cold one-shot `FULL_ATTN` blocks (`105 → 114` evictions, 0% hit gain); `AdaptiveRetentionEviction` protects only `hit_count > 0`, eliminating that regression.

## Limitations
- CPU simulation only (no CUDA/Triton/vLLM runtime execution).
- Host RAM was constrained during development (`1.54 GB` free, GTX 1650 `4 GB` VRAM).
- Upstream compatibility requires real vLLM checkout + GPU/CPU test execution (see [UPSTREAM_MAPPING.md](UPSTREAM_MAPPING.md)).

## License & Contribution Plan
- **License:** Apache 2.0 (matching `vllm-project/vllm`).
- **Contribution route:** Validate against live `vllm-project/vllm` branch and `tests/v1/core/test_prefix_caching.py` before opening any PR referencing `#53786`.
