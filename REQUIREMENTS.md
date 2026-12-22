# MemPilot-AI — Requirements

## Functional
- Memory estimation and admission control before admitting requests.
- Paged block allocation with fragmentation tracking and compaction metrics.
- KV-cache ownership, reference counting, safe LRU/group-aware eviction, and copy-on-write prefix sharing.
- Fine-grained sliding-window prefix matching with interior-block eviction revalidation (`vllm#53786`).
- Per-KV-cache-group retention policies (`full` vs `sliding_window` vs `hit_inert_draft`, `vllm#54661`).
- Adaptive batching, fair scheduling (DRR/aging), and explicit backpressure.
- Transactional allocation with rollback, bounded retries, and cancellation cleanup (zero leaked blocks).
- Deterministic CPU simulator (zero GPU required) + separate pluggable real inference backend interface.
- Minimal CLI (`mempilot sim`, `mempilot bench`, `mempilot verify`).

## Non-Functional
- **Language:** Python 3.11+ (tested on Python 3.14.10). Optional C++/CUDA/Triton only if profiling justifies.
- **Dependencies:** Stdlib-first; minimal test tooling (`pytest`, optional `hypothesis`). No DB, frontend, or paid APIs.
- **Reproducibility:** Seeded deterministic simulation; exact JSON/Markdown benchmark artifacts.
- **Hardware fit:** Runs comfortably under `< 512 MB` RAM on CPU (current host has 1.54 GB free RAM, 4 GB GTX 1650 VRAM).
- **Honesty:** Never fabricate benchmark numbers or skip failing tests.
