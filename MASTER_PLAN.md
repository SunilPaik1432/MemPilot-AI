# MemPilot-AI — Master Plan

**Goal:** Build a technically strong, measurable Python-first LLM KV-cache memory-management engine inspired by verified unresolved Mistral/SWA serving issues in vLLM (`vllm-project/vllm#53786`, related RFC `#54661`).

**Target:** 5-hour local development completion, zero paid APIs, deterministic CPU simulator + optional real local backend.

## Phases
- **Phase 0 — Verify (DONE):** Hardware/tool audit, live issue verification, cross-engine comparison, licensing & route check.
- **Phase 1 — Design (DONE — Awaiting Approval):** Architecture, invariants, baseline vs. optimized algorithms, verification & benchmark plan.
- **Phase 2 — Implement (GATED):** Modular engine, CLI, baseline & optimized schedulers/allocators, optional local backend adapter.
- **Phase 3 — Verify (PENDING):** Unit, integration, property-based, stress, fault-injection, memory-leak, regression, Docker & benchmark suites.

## Approval Gate
Stop after Phase 1. Do not begin Phase 2 implementation until user approves:
1. Primary issue focus (`vllm#53786` + `#54661` SWA/hybrid prefix-cache & retention).
2. Python-first architecture (simulator + optional local Ollama/tiny-HF backend).
3. Askable compliance separation (private assessment stays decoupled; no external submission/agreement acceptance).
