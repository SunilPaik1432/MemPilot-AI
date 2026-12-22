# MemPilot-AI — Research

## 1. Repository Status Note (Critical)
- `mistralai/mistral-inference` was **archived (read-only) on June 16, 2026** (Apache 2.0). Mistral AI recommends **vLLM** for production serving of Mistral-family models (including Sliding Window Attention architectures).

## 2. Verified Unresolved Issues (vLLM, Apache 2.0)
| Issue | Title | Status | URL |
| :--- | :--- | :--- | :--- |
| **#53786** (Primary) | `[Feature][KV cache] Support fine-grained prefix hits for sliding-window groups` | **Open** | https://github.com/vllm-project/vllm/issues/53786 |
| **#54661** (Related RFC) | `[RFC]: Per-KV-cache-group prefix-cache retention, with a hit-min exemption for hit-inert EAGLE sliding-window draft groups` | **Open** | https://github.com/vllm-project/vllm/issues/54661 |

### Problem Summary
- Block-aligned prefix matching drops valid partial hits on Sliding-Window Attention (SWA) boundaries, causing redundant prefill compute and lower hit rates.
- Unvalidated partial tail hits risk reading stale/evicted interior window blocks (correctness bug if endpoint survives after interior eviction).
- In hybrid/draft workloads, hit-inert sliding-window groups can pollute the prefix cache and evict high-value shared full-attention prefix blocks.

## 3. Licensing & Contribution Route
- **vLLM License:** Apache 2.0 (`https://github.com/vllm-project/vllm/blob/main/LICENSE`).
- **Contribution Route:** `https://github.com/vllm-project/vllm/blob/main/CONTRIBUTING.md` (fork + PR, issue reference).

## 4. Cross-Engine Comparison
| Aspect | Transformers | vLLM | SGLang | llama.cpp |
| :--- | :--- | :--- | :--- | :--- |
| KV Memory | Contiguous tensors | PagedAttention (blocks) | Paged blocks + Radix tree | Pre-allocated context buffers / mmap |
| Prefix Sharing | None native | APC (hash-based blocks) | RadixAttention (hierarchical trie) | Session save / basic slot caching |
| Sliding Window | FlashAttn / `SlidingWindowCache` | Block-level SWA manager (fine-grained hits open: #53786) | Integrated with tree eviction | Circular buffer rollover |
| Target Hardware | Research CPU/GPU | Data-center GPU | Data-center GPU | Local CPU / Apple Silicon / edge GPU |

## 5. Hardware & Environment Audit (Local)
- **CPU:** 16 logical cores
- **RAM:** 15.84 GB total, **1.54 GB available** (tight!)
- **GPU:** NVIDIA GeForce GTX 1650 — 4096 MiB VRAM, CUDA 12.6, Driver 561.09, WDDM
- **Disk:** C: 13.0 GB free, D: 165.4 GB free
- **Python:** 3.14.10
- **Git:** 2.56.0.windows.4
- **Docker:** 29.10.1 (config access denied in sandbox; daemon unverified)
- **Ollama:** Client 0.40.25 (daemon not running / unreachable in sandbox)
- **Workspace:** `D:\Sunil-Resume-Projects\MemPilot-AI` (exists, contains `.git`)

## 6. Selected Scope
Reproduce `#53786` + `#54661` mechanics in a deterministic Python CPU simulator comparing:
1. **Baseline:** Block-aligned prefix cache + uniform global LRU eviction + static admission.
2. **Optimized (MemPilot):** Fine-grained SWA prefix matcher with interior-block revalidation + per-group retention/hit-min policy + transactional allocator & adaptive batching.
