# MemPilot-AI — Task Tracker

| Phase | Task | Status | Notes |
| :--- | :--- | :--- | :--- |
| 0 | Inspect hardware, RAM, GPU, Python, Git, Docker, Ollama | DONE | 16 cores, 15.84 GB RAM (1.54 GB free), GTX 1650 4 GB |
| 0 | Verify unresolved Mistral/vLLM KV-cache issue | DONE | `mistral-inference` archived; selected `vllm#53786` + `#54661` (Open) |
| 0 | Compare vLLM, SGLang, llama.cpp, Transformers | DONE | Recorded in `RESEARCH.md` |
| 1 | Write architecture & all 10 persistent docs | DONE | Approved for CPU prototype |
| 2 | Implement core engine (`mempilot/`), oracle & CLI | DONE | Stdlib-only Python, zero heavy deps |
| 3 | Investigate `57 → 114` eviction regression & adaptive retention | DONE | Root cause isolated; adaptive eliminates pinning regression |
| 3 | Multi-seed 8-workload × 5-policy ablation + `tracemalloc` | DONE | 200 runs recorded in `BENCHMARK_REPORT.md` |
| 3 | 50-seed property test & `seed=39` SWA trim bug fix | DONE | Fixed `find_coordinated_hit` rebuild-at-`common` |
| 3 | Stress tests (100 / 1,000 / 10,000 requests) | DONE | All pass (`oracle_violations=0`, `leaked_blocks=0`) |
| 4 | Upstream vLLM `#53786` path/API mapping | DONE | Recorded in `UPSTREAM_MAPPING.md` (no untested patch claimed) |
| 4 | Profile & optimize `_hash_tokens` hotspot | DONE | `10× fine_grained`: **1.186s → 0.094s (12.6× faster)** |
| 4 | Offline unprivileged Docker build & test (`--network=none`) | DONE | `mempilot-ai:0.1.0` passed **19/19 tests in 15.252s** (prior to backend extension) |
| 4 | Professional `README.md` & `ASKABLE_DESIGN_OUTLINE.md` | DONE | Committed locally; zero external submissions |
| 5 | Implement pluggable backend (`mempilot/backend.py`) & recovery executor | DONE | `MockBackend`, `OllamaBackend`, `OpenAICompatibleBackend`, `ResilientBackendExecutor` (retries, circuit breaker, fallback) |
| 5 | Add CoW block cloning, free-list compaction & DRR tenant fairness | DONE | `cow_clone_block`, `compact_free_list`, DRR deficit in `FairScheduler` |
| 5 | Integrate backend + recovery into `KVSimulator` & `cli.py` | DONE | `--backend` flag on `sim`, `mempilot backend` probe command |
| 5 | Targeted backend/recovery/CoW tests & benchmark validation | DONE | **25/25 pytest passed (11.95s)**; mock backend latency **1.821 ms → 1.246 ms (-31.6%)** |
| 6/7 | Commit Phase 5 locally (`38adac6`) & start existing Ollama daemon | DONE | Reused installed `qwen2.5:3b` (1.9 GB); zero downloads |
| 6/7 | Fix hybrid eviction churn (`HIT_INERT_DRAFT` RFC `#54661` exemption) | DONE | `hybrid_draft_pressure` evictions: **105 → 43 (-59.0% vs `fine_grained`, -24.6% vs `baseline` 57)**, `draft_evictions=0`, hit rate `24.85%` |
| 6/7 | Real Ollama `qwen2.5:3b` benchmark (`mempilot real-bench`) | DONE | `avg_wall_ms`: **943.4 → 416.8 ms (-55.8%)**; `avg_prompt_eval_ms`: **485.39 → 172.72 ms (-64.4%)** |
| 6/7 | Concurrency, cancellation, memory pressure, DRR fairness & OOM recovery tests | DONE | **30/30 pytest passed (11.77s)**; `leaked_blocks=0`, `oracle_violations=0` |
| Final | Controlled 36-req/mode 3-way randomized Ollama benchmark (`qwen2.5:3b`) | DONE | **36/36** correct; separated native Ollama reuse (`p50_wall` `-63.8%`) from MemPilot (`sim_hit=76.02%`, `viol=0`, `leak=0`) |
| Final | Lightweight vLLM feasibility assessment & 64-bit RSS fix | DONE | Documented in `UPSTREAM_MAPPING.md`; host (`1.54 GB` free RAM) cannot fit `vllm`/`torch` |
| Gate | Profile p95 latency, verify RSS, add Linux CI & finalize README/checklist | DONE | `sim_avg_wall_ms=3.09 ms`, `process_rss_mb=31.14 MB`, `.github/workflows/ci.yml`, `README.md` |
| Upstream | Implement `#54661` per-group retention & hit-min exemption in `vllm-upstream` | DONE | Branch `fix/per-group-retention-54661` (`79bff30` over `1d6fc7f`), exported `patches/vllm_54661_per_group_retention.patch` |
| Upstream | Genuine Linux CI validation against `vllm` CPU wheel + patched `vllm-src` | DONE | GitHub Actions run `51243033391`: `mempilot-unit` (21s) & `vllm-upstream-check` (4m6s, **22 passed**) |
| Release | Prepare upstream PR package (`patches/UPSTREAM_PR_54661.md`) | DONE | Ready for owner review; no upstream PR opened |
