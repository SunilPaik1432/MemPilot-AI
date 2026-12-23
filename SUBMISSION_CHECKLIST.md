# MemPilot-AI — Submission Checklist

## Public Engineering Artifact (`MemPilot-AI`)
- [x] Phase 0 hardware & tool inspection completed
- [x] Phase 0 verified unresolved issue (`vllm#53786`, `#54661`)
- [x] Phase 1 architecture & persistent docs created
- [x] Phase 2 modular stdlib-only implementation + oracle + CLI
- [x] Phase 3 hardening: 50-seed property tests, `seed=39` fix, 100/1k/10k stress, 200-run ablation
- [x] Phase 4 hotspot optimization (**12.6× faster** `fine_grained` kernel)
- [x] Phase 4 offline unprivileged Docker build & run (**19/19 passed**)
- [x] Phase 4 `README.md`, `UPSTREAM_MAPPING.md`, `ASKABLE_DESIGN_OUTLINE.md`
- [x] Phase 5 pluggable backend (`mempilot/backend.py`), recovery executor, CoW cloning, DRR fairness & 25/25 passing tests (`38adac6`)
- [x] Phase 6/7 hybrid eviction fix (`105 → 43`), real Ollama `qwen2.5:3b` benchmark (`-55.8%` wall, `-64.4%` prefill), concurrency/fairness/pressure/recovery tests (`30/30` passed)
- [x] Release gate: p95 latency profiled (`sim_avg_wall_ms=3.09 ms`), 64-bit RSS verified (`31.14 MB`), [.github/workflows/ci.yml](.github/workflows/ci.yml) added, `README.md` finalized
- [x] Public GitHub repository published: https://github.com/SunilPaik1432/MemPilot-AI (Apache 2.0 `LICENSE`, secrets/audit clean)
- [x] Upstream `#54661` patch + genuine vLLM CPU CI validated (`51243033391`: **22 passed**); PR package prepared in [patches/UPSTREAM_PR_54661.md](patches/UPSTREAM_PR_54661.md)

## External / Askable Actions (Blocked Pending Explicit User Approval)
- [ ] Upstream vLLM checkout + PR (never push/open without user approval)
- [ ] Askable agreements / task creation / trajectory / SHA submission (never without user approval)
