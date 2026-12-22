# MemPilot-AI — Architecture

## Design Principles
Python-first, stdlib-core, deterministic, zero-GPU-required simulator decoupled from optional real inference backends.

## Module Layout (Proposed)
```text
mempilot/
  config.py          # Model, KV-group, pool, and policy dataclasses
  models.py          # Request, Block, KVGroup, Snapshot, Metrics
  estimator.py       # Memory estimation & admission control
  allocator.py       # Paged block pool, refcounts, transactional alloc/rollback
  prefix_cache.py    # Baseline (block-aligned) vs. Fine-grained SWA matcher + revalidation
  eviction.py        # Uniform LRU vs. per-group retention (full / swa / hit-inert exemption)
  scheduler.py       # Adaptive batching, fair queuing, backpressure, cancellation cleanup
  simulator.py       # Deterministic seeded event-driven CPU simulator
  backend.py         # Pluggable inference backend interface (Mock/Ollama/optional HF)
  benchmarks.py      # Reproducible workload suite (multi-turn, shared-prefix, SWA-hybrid, burst)
  cli.py             # CLI entry point (sim, bench, verify)
tests/
  unit/ integration/ property/ stress/ fault_injection/
```

## Core Algorithms & Invariants
1. **Transactional Allocation:** `begin_tx()` -> reserve blocks per KV group -> on failure/cancel, `rollback_tx()` restores free list & refcounts atomically.
   - *Invariant:* `free_blocks + active_unique_blocks + cached_evictable_blocks == total_blocks`.
2. **Fine-Grained SWA Prefix Hit (`vllm#53786`):**
   - Index both full block hashes and partial-tail SWA endpoints.
   - Before granting a hit on window `[end - W, end)`, **revalidate** every interior block in the window run; if any interior block was evicted, demote to miss (no stale reads).
3. **Per-Group Retention (`vllm#54661`):**
   - Separate retention classes: `FULL_ATTN` (protected/higher weight), `SLIDING_WINDOW` (window-bounded), `HIT_INERT_DRAFT` (hit-min exemption; cannot evict shared full-attention prefixes).
4. **Adaptive Batching & Backpressure:**
   - Dynamic token budget bounded by estimator headroom; fair deficit round-robin with aging; bounded retries and clean cancellation drain.
5. **Metrics Tracked:** Peak memory, internal/external fragmentation, prefix hit rate (full vs. partial), false/stale-hit count (must be `0`), eviction thrash, p50/p95 latency, throughput (tok/s), leaked blocks (must be `0`).
