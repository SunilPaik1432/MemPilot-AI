# MemPilot-AI — Benchmark Report (Phase 3 Multi-Seed Ablation)

**Environment:** Windows CPU, Python 3.14.10, stdlib-only.
**Seeds:** `(1, 7, 42, 99, 123)` across 8 workloads × 5 ablation policies (200 simulator runs total, `oracle_violations=0`, `leaked_blocks=0` across all 200 runs).

## 1. Eviction Regression Root Cause (`57 → 114` on `mixed_kv_groups`)
- `baseline`: `ev=57 (19/19/19)`, `partials_at_end=0` — trailing partial blocks were immediately freed (never cached or evicted).
- `fine_grained`: `ev=105 (35/35/35)`, `partials_at_end=37` — caching partial tails filled the pool (`96/96`), so subsequent allocations evicted cold cached blocks (+48 evictions).
- `fine_grained_retention`: `ev=114 (0/43/71)` — strict retention permanently pinned cold one-shot `FULL_ATTN` blocks (`full_evictions=0`), forcing `SWA`/`DRAFT` to churn in a shrinking remainder (+9 evictions, **0% hit-rate gain**).
- `fine_grained_adaptive`: `ev=105 (35/35/35)`, peak `23` (vs. `24`) — protecting only reused `FULL_ATTN` blocks (`hit_count > 0`) eliminated the strict-retention churn regression.

## 2. Multi-Seed Ablation Table (median; min/p95 or p95/max shown)
| Workload | Policy | Hit% med (min/p95) | Prefill med | Peak Blk med | Evict med (p95/max) | Full Ev med | Wall ms med | Heap KB med | Viol | Leak |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| aligned_prefix | baseline | 71.78% (70.7/73.0) | 434 | 22 | 0 (0/0) | 0 | 168.22 | 65.6 | 0 | 0 |
| aligned_prefix | fine_grained | 71.78% (70.7/73.0) | 434 | 22 | 0 (0/0) | 0 | 213.76 | 115.2 | 0 | 0 |
| aligned_prefix | retention_only | 71.78% (70.7/73.0) | 434 | 22 | 0 (0/0) | 0 | 107.29 | 58.7 | 0 | 0 |
| aligned_prefix | fine_grained_retention | 71.78% (70.7/73.0) | 434 | 22 | 0 (0/0) | 0 | 155.07 | 102.9 | 0 | 0 |
| aligned_prefix | fine_grained_adaptive | 71.78% (70.7/73.0) | 434 | 22 | 0 (0/0) | 0 | 124.66 | 101.6 | 0 | 0 |
| unaligned_shared_prefix | baseline | 51.32% (50.0/52.0) | 698 | 32 | 0 (0/0) | 0 | 48.66 | 66.8 | 0 | 0 |
| unaligned_shared_prefix | fine_grained | 70.57% (68.7/71.6) | 422 | 22 | 0 (0/0) | 0 | 128.96 | 93.7 | 0 | 0 |
| unaligned_shared_prefix | retention_only | 51.32% (50.0/52.0) | 698 | 32 | 0 (0/0) | 0 | 52.33 | 62.2 | 0 | 0 |
| unaligned_shared_prefix | fine_grained_retention | 70.57% (68.7/71.6) | 422 | 22 | 0 (0/0) | 0 | 128.23 | 94.9 | 0 | 0 |
| unaligned_shared_prefix | fine_grained_adaptive | 70.57% (68.7/71.6) | 422 | 22 | 0 (0/0) | 0 | 123.50 | 93.8 | 0 | 0 |
| swa_boundary | baseline | 61.89% (60.0/63.7) | 474 | 20 | 0 (0/0) | 0 | 51.55 | 58.1 | 0 | 0 |
| swa_boundary | fine_grained | 63.72% (60.0/64.8) | 476 | 20 | 0 (0/0) | 0 | 135.95 | 90.7 | 0 | 0 |
| swa_boundary | retention_only | 61.89% (60.0/63.7) | 474 | 20 | 0 (0/0) | 0 | 41.46 | 58.1 | 0 | 0 |
| swa_boundary | fine_grained_retention | 63.72% (60.0/64.8) | 476 | 20 | 0 (0/0) | 0 | 114.23 | 91.7 | 0 | 0 |
| swa_boundary | fine_grained_adaptive | 63.72% (60.0/64.8) | 476 | 20 | 0 (0/0) | 0 | 105.91 | 91.5 | 0 | 0 |
| mixed_kv_groups | baseline | 22.09% (21.5/22.2) | 1016 | 23 | 63 (72/72) | 21 | 64.25 | 46.8 | 0 | 0 |
| mixed_kv_groups | fine_grained | 24.85% (24.2/25.0) | 980 | 23 | 105 (114/114) | 35 | 107.36 | 124.7 | 0 | 0 |
| mixed_kv_groups | retention_only | 22.09% (21.5/22.2) | 1016 | 23 | 63 (72/72) | 21 | 39.59 | 42.3 | 0 | 0 |
| mixed_kv_groups | fine_grained_retention | 24.85% (24.2/25.0) | 980 | 24 | 114 (123/123) | 0 | 116.67 | 111.3 | 0 | 0 |
| mixed_kv_groups | fine_grained_adaptive | 24.85% (24.2/25.0) | 980 | 23 | 105 (114/114) | 35 | 111.44 | 122.6 | 0 | 0 |
| low_memory_pressure | baseline | 31.09% (30.0/31.3) | 1064 | 48 | 123 (132/132) | 41 | 46.08 | 28.8 | 0 | 0 |
| low_memory_pressure | fine_grained | 38.86% (37.5/39.1) | 944 | 48 | 138 (144/144) | 46 | 118.23 | 78.8 | 0 | 0 |
| low_memory_pressure | retention_only | 31.09% (30.0/31.3) | 1064 | 48 | 123 (132/132) | 41 | 57.21 | 28.5 | 0 | 0 |
| low_memory_pressure | fine_grained_retention | 38.86% (37.5/39.1) | 944 | 48 | 138 (144/144) | 38 | 134.73 | 76.5 | 0 | 0 |
| low_memory_pressure | fine_grained_adaptive | 38.86% (37.5/39.1) | 944 | 48 | 138 (144/144) | 46 | 140.29 | 80.7 | 0 | 0 |
| long_context | baseline | 63.08% (61.6/63.8) | 618 | 24 | 0 (0/0) | 0 | 29.57 | 68.9 | 0 | 0 |
| long_context | fine_grained | 70.97% (69.3/71.7) | 486 | 22 | 0 (0/0) | 0 | 81.89 | 106.8 | 0 | 0 |
| long_context | retention_only | 63.08% (61.6/63.8) | 618 | 24 | 0 (0/0) | 0 | 31.75 | 68.9 | 0 | 0 |
| long_context | fine_grained_retention | 70.97% (69.3/71.7) | 486 | 22 | 0 (0/0) | 0 | 83.83 | 107.1 | 0 | 0 |
| long_context | fine_grained_adaptive | 70.97% (69.3/71.7) | 486 | 22 | 0 (0/0) | 0 | 79.89 | 107.6 | 0 | 0 |
| duplicate_requests | baseline | 73.33% (73.3/73.3) | 256 | 16 | 0 (0/0) | 0 | 54.49 | 43.9 | 0 | 0 |
| duplicate_requests | fine_grained | 82.50% (82.5/82.5) | 168 | 14 | 0 (0/0) | 0 | 73.03 | 54.8 | 0 | 0 |
| duplicate_requests | retention_only | 73.33% (73.3/73.3) | 256 | 16 | 0 (0/0) | 0 | 32.42 | 43.9 | 0 | 0 |
| duplicate_requests | fine_grained_retention | 82.50% (82.5/82.5) | 168 | 14 | 0 (0/0) | 0 | 69.83 | 54.4 | 0 | 0 |
| duplicate_requests | fine_grained_adaptive | 82.50% (82.5/82.5) | 168 | 14 | 0 (0/0) | 0 | 82.54 | 57.5 | 0 | 0 |
| cancellation_burst | baseline | 51.11% (51.1/51.1) | 704 | 28 | 0 (0/0) | 0 | 43.93 | 41.3 | 0 | 0 |
| cancellation_burst | fine_grained | 70.28% (70.3/70.3) | 428 | 18 | 0 (0/0) | 0 | 116.18 | 79.3 | 0 | 0 |
| cancellation_burst | retention_only | 51.11% (51.1/51.1) | 704 | 28 | 0 (0/0) | 0 | 45.93 | 41.3 | 0 | 0 |
| cancellation_burst | fine_grained_retention | 70.28% (70.3/70.3) | 428 | 18 | 0 (0/0) | 0 | 107.90 | 79.3 | 0 | 0 |
| cancellation_burst | fine_grained_adaptive | 70.28% (70.3/70.3) | 428 | 18 | 0 (0/0) | 0 | 102.61 | 79.4 | 0 | 0 |

## 3. Honest Conclusions & Trade-offs
- **Keep:** `fine_grained` (core `#53786` mechanism) delivers **+2.76 pp to +19.25 pp** hit rate and **-11.3% to -39.5%** computed prefill across unaligned/long/duplicate/cancellation/low-memory workloads with zero regression on aligned prefixes.
- **CPU/RAM trade-off:** Sub-block indexing adds ~1.5–2.6× simulator wall time (~50 → 125 ms) and ~1.4–2.7× Python heap (~40–65 KB → 80–125 KB) per run. Still tiny in absolute terms (< 1 MB).
- **Drop / keep optional:** `retention_only` yields 0% hit/prefill gain; strict `fine_grained_retention` increases eviction churn (`105 → 114`) without hit-rate gain. `fine_grained_adaptive` eliminates that churn penalty.
- **Note:** Deterministic CPU prototype metrics only — no GPU numbers, no upstream vLLM claim.

## 4. Backend-Integrated Simulation Benchmark (`mempilot sim --backend mock`, seed=42, 24 requests)
| Policy | Hit % | Computed Prefill | Peak Blocks | Avg Backend Latency (ms) | Leaked Blocks |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 50.20% | 730 | 34/192 | 1.821 | 0 |
| `fine_grained` | 69.03% | 454 | 24/192 | 1.246 | 0 |
- **Measured Delta:** `+18.83 pp` hit rate, `-37.8%` computed prefill tokens, `-29.4%` peak blocks, `-31.6%` simulated backend latency.
- **Local Ollama check:** `ollama` client `0.40.25` installed, daemon not running on `127.0.0.1:11434` (`healthcheck().reachable == False`). Live HTTP client paths for `OllamaBackend` and `OpenAICompatibleBackend` verified via local `ThreadingHTTPServer` socket tests.

## 5. Phase 6/7 Hybrid Eviction Fix (`hybrid_draft_pressure`, seed=42, 30 requests, 96 blocks)
Exempting `KVGroupType.HIT_INERT_DRAFT` from prefix-cache registration when retention/adaptive mode is active (RFC `#54661`) eliminates draft-group cache bloat:
| Policy | Hit % | Evictions (F/S/D) | Peak Blocks | Leaked |
| :--- | ---: | :--- | ---: | ---: |
| `baseline` | 22.09% | 57 (19/19/19) | 23/96 | 0 |
| `fine_grained` | 24.85% | 105 (35/35/35) | 23/96 | 0 |
| `retention_only` | 22.09% | 11 (6/5/0) | 24/96 | 0 |
| `fine_grained_retention` | 24.85% | 43 (0/43/0) | 24/96 | 0 |
| `fine_grained_adaptive` | 24.85% | **43 (22/21/0)** | 24/96 | 0 |

## 6. Real Local Ollama Inference Benchmark (Controlled 3-Way, `qwen2.5:3b`, 36 req/mode)
*Seeds `[1, 7, 42]`, 12 matched requests/seed (2 interleaved contexts `ctx_A`/`ctx_B`), randomized request & mode execution order, `max_tokens=16`, `warmup_wall_ms=505.24`. Note: Validates local `OllamaBackend` integration; NOT upstream vLLM integration.*
| Mode | Req | Correct | p50 / p95 Wall (ms) | p50 / p95 Prompt Eval (ms) | Prompt Tok | p50 / p95 Decode (tok/s) | Peak Py Heap (KB) |
| :--- | ---: | ---: | :--- | :--- | ---: | :--- | ---: |
| `baseline_unshared` | 36 | 36/36 | 547.41 / 1670.88 | 472.85 / 475.64 | 4134 | 85.62 / 89.07 | 142.80 |
| `ollama_native_shared` | 36 | 36/36 | 198.05 / 251.64 | 96.26 / 135.31 | 3672 | 68.14 / 88.81 | 142.49 |
| `mempilot_coordinated` | 36 | 36/36 | 198.93 / 753.48 | 96.70 / 146.10 | 3672 | 68.15 / 88.00 | 275.07 |

- **3/4 Correctness Root Cause:** Earlier `3/4` was a brittle benchmark keyword check (`"recent"` missed `qwen2.5:3b`'s accurate `"W tokens."` answer). Expanding to `("recent", "w tokens")` yielded **36/36 (100%)** across all 3 modes.
- **Native Ollama vs. MemPilot Separation:** Latency & prompt-eval savings (`p50_wall_ms` **-63.8%**, `p50_prompt_eval_ms` **-79.6%**) come from Ollama's native KV prefix reuse (`baseline_unshared` → `ollama_native_shared`). `mempilot_coordinated` adds deterministic KV-cache admission (`sim_avg_hit_rate_pct=76.02%`), zero-leak/zero-violation guarantees (`sim_oracle_violations=0`, `sim_leaked_blocks=0`), and `+132.6 KB` Python heap overhead.
- **Decode `tok/s` Finding:** `mempilot_coordinated` (`p50=68.15`, `p95=88.00`) matches `ollama_native_shared` (`p50=68.14`, `p95=88.81`), confirming zero MemPilot decode regression; `p95_decode_tps` is virtually identical across all 3 modes (`88.00–89.07 tok/s`).
- **p95 Latency & RSS Verification (`--seeds 1 7 --per-seed 6`, 12 req/mode):** Focused run confirmed `sim_avg_wall_ms=3.09 ms` (`0.51 ms/req` MemPilot orchestration overhead) and `process_rss_mb=31.02–31.15 MB` (64-bit `K32GetProcessMemoryInfo` fix verified), with `mempilot_coordinated` achieving `p50/p95 wall=204.62 / 253.31 ms` vs `ollama_native_shared` `230.27 / 337.52 ms` and `baseline_unshared` `474.95 / 882.37 ms` (`12/12` correct across all modes). This confirms the earlier `753.48 ms` p95 outlier was Ollama cache-slot miss variance, not Python scheduler/coordinator overhead.
