# MemPilot-AI — Decision Log

| Date | ID | Decision | Rationale |
| :--- | :--- | :--- | :--- |
| 2026-12-23 | D-001 | Pivot target repo from `mistralai/mistral-inference` to `vllm-project/vllm` | `mistral-inference` was archived read-only on June 16, 2026; vLLM is Mistral AI's recommended production serving engine. |
| 2026-12-23 | D-002 | Select `vllm#53786` (primary) + `#54661` (related RFC) | Both verified Open, directly target SWA/hybrid KV-cache prefix hits & eviction retention, reproducible with measurable metrics. |
| 2026-12-23 | D-003 | Python-first deterministic CPU simulator + pluggable backend | Local GTX 1650 (4 GB VRAM, WDDM) and 1.54 GB free RAM cannot run full vLLM CUDA; simulator enables exact, reproducible, fast verification. |
| 2026-12-23 | D-004 | Defer C++/CUDA/Triton | No profiling evidence yet; keep minimal dependencies & 5-hour target. |
| 2026-12-23 | D-005 | Stop at Phase 1 approval gate | Honor explicit user instruction before any implementation. |
