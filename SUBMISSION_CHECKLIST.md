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
- [x] Phase 5 pluggable backend (`mempilot/backend.py`), recovery executor, CoW cloning, DRR fairness & 25/25 passing tests
- [ ] Local git commit of Phase 5 changes (pending or ready)

## External / Askable Actions (Blocked Pending Explicit User Approval)
- [ ] Upstream vLLM checkout + PR (never push/open without user approval)
- [ ] Askable agreements / task creation / trajectory / SHA submission (never without user approval)
