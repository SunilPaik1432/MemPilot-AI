# Askable Assessment Design Outline (Separate Private Track)

> **Status:** DESIGN OUTLINE ONLY. Do not create tasks, accept agreements, or submit externally without explicit user approval.

## Proposed Standalone Task Concept
- **Domain:** Systems / ML Infrastructure (LLM KV-cache memory management, pure Python stdlib).
- **Problem Statement:** Given a buggy multi-group paged KV-cache prefix coordinator supporting `FULL_ATTN` and `SLIDING_WINDOW` layers with sub-block prefix matching, fix:
  1. Missing sub-block checkpoint registration for unaligned shared prefixes.
  2. Stale partial-tail hits when an interior sliding-window block has been evicted.
  3. Coordinated-hit trimming bug exposing `NULL_BLOCK_ID` padding inside a shorter active sliding window (`seed=39` class bug).
- **Environment:** Pinned offline `python:3.12-slim` container, unprivileged user, zero network, zero GPU.
- **Deterministic Verifier (Harbor):**
  - Independent `CorrectnessOracle` verifying live physical block ownership, exact token slices, and window padding across fixed + hidden seeded workloads.
  - Block conservation & leak invariants (`free + active + evictable == total`, `leaked == 0`).
  - Quantitative hit-rate / prefill threshold verifying fine-grained reuse strictly outperforms block-aligned baseline on unaligned workloads.
  - Oracle solution scores `1.0`, unmodified starter repo (NOP) scores `0.0`.
- **Compliance Gates Before Any Action:**
  - Verify MCP OAuth, `participant_whoami`, assigned assessment type (`Frontier` vs. ordinary `TB4`), explicit agreement approval, GitHub/Discord linking, idea approval (limit: 5 ideas, 8 versions, max 3 failed).
