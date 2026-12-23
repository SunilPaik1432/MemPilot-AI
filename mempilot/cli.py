"""Command-line entry point for MemPilot-AI."""

from __future__ import annotations

import argparse
import json
import sys

from .backend import BackendRequest, create_backend
from .benchmarks import format_comparison_markdown, make_unaligned_shared_prefix_workload, run_comparison
from .config import EngineConfig, PolicyMode
from .simulator import KVSimulator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mempilot", description="MemPilot-AI CPU KV-cache prototype")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("sim", help="Run a single deterministic simulation")
    p_sim.add_argument("--policy", choices=[m.value for m in PolicyMode], default=PolicyMode.FINE_GRAINED.value)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--blocks", type=int, default=192)
    p_sim.add_argument("--count", type=int, default=24)
    p_sim.add_argument("--backend", choices=["none", "mock", "ollama", "openai"], default="none")
    p_sim.add_argument("--backend-url", default=None)
    p_sim.add_argument("--backend-model", default=None)

    p_bench = sub.add_parser("bench", help="Compare baseline vs fine-grained vs retention policies")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--json", action="store_true")

    sub.add_parser("verify", help="Run quick invariant & oracle smoke verification")

    p_backend = sub.add_parser("backend", help="Probe or run a pluggable inference backend")
    p_backend.add_argument("--kind", choices=["mock", "ollama", "openai"], default="mock")
    p_backend.add_argument("--url", default=None)
    p_backend.add_argument("--model", default=None)
    p_backend.add_argument("--prompt", default=None)

    p_rbench = sub.add_parser("real-bench", help="Run controlled 3-way real Ollama benchmark")
    p_rbench.add_argument("--url", default="http://127.0.0.1:11434")
    p_rbench.add_argument("--model", default="qwen2.5:3b")
    p_rbench.add_argument("--max-tokens", type=int, default=16)
    p_rbench.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 42])
    p_rbench.add_argument("--per-seed", type=int, default=12)

    args = parser.parse_args(argv)

    if args.command == "sim":
        cfg = EngineConfig(total_blocks=args.blocks, policy_mode=PolicyMode(args.policy))
        specs = make_unaligned_shared_prefix_workload(seed=args.seed, count=args.count)
        backend = (
            create_backend(args.backend, base_url=args.backend_url, model=args.backend_model)
            if args.backend != "none"
            else None
        )
        sim = KVSimulator(cfg, backend=backend)
        res = sim.run(specs, workload_name="unaligned_shared_prefix")
        payload = {"prefix_hit_rate_pct": res.metrics.prefix_hit_rate_pct, **res.metrics.__dict__}
        if sim.backend_executor is not None:
            payload["backend"] = args.backend
            payload["backend_responses"] = len(sim.backend_responses)
            payload["backend_avg_latency_ms"] = round(
                sum(r.latency_ms for r in sim.backend_responses) / max(1, len(sim.backend_responses)), 3
            )
            payload["backend_recovery"] = sim.backend_executor.stats.__dict__
        print(json.dumps(payload, indent=2))
        return 0 if res.metrics.oracle_violations == 0 and res.metrics.leaked_blocks == 0 else 1

    if args.command == "bench":
        rows = run_comparison(seed=args.seed)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(format_comparison_markdown(rows))
        ok = all(r["oracle_violations"] == 0 and r["leaked_blocks"] == 0 for r in rows)
        return 0 if ok else 1

    if args.command == "verify":
        rows = run_comparison(seed=42)
        violations = sum(r["oracle_violations"] for r in rows)
        leaks = sum(r["leaked_blocks"] for r in rows)
        print(f"verify: runs={len(rows)} oracle_violations={violations} leaked_blocks={leaks}")
        return 0 if violations == 0 and leaks == 0 else 1

    if args.command == "backend":
        backend = create_backend(args.kind, base_url=args.url, model=args.model)
        health = backend.healthcheck()
        out: dict[str, object] = {"health": health.__dict__}
        if args.prompt is not None and health.reachable:
            resp = backend.generate(BackendRequest(request_id="cli-probe", prompt=args.prompt, max_tokens=16))
            out["response"] = resp.__dict__
        print(json.dumps(out, indent=2))
        return 0 if health.reachable else 1

    if args.command == "real-bench":
        import ctypes
        import ctypes.wintypes
        import math
        import os
        import random
        import tracemalloc
        from .backend import OllamaBackend
        from .models import RequestSpec

        def _get_rss_mb() -> float:
            if os.name != "nt":
                return 0.0
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(_PMC),
                ctypes.wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
            h = k32.GetCurrentProcess()
            if k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
            return 0.0

        def _pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            s = sorted(vals)
            idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
            return round(s[idx], 2)

        backend = OllamaBackend(base_url=args.url, model=args.model, timeout_s=180.0)
        health = backend.healthcheck()
        if not health.reachable:
            print(json.dumps({"error": "Ollama unreachable", "detail": health.detail}, indent=2))
            return 1

        warmup = backend.generate(BackendRequest(request_id="warmup", prompt="Say OK.", max_tokens=2))

        ctx_a = (
            "You are a concise systems assistant answering factual questions about KV-cache memory management. "
            "PagedAttention partitions KV-cache into fixed-size physical blocks mapped via a per-request block table. "
            "Sliding Window Attention keeps only the most recent W tokens active while Full Attention retains the full prefix. "
            "Always answer with a single short phrase.\n"
        )
        ctx_b = (
            "You are a concise systems assistant answering factual questions about prefix-cache eviction. "
            "Automatic Prefix Caching hashes token blocks so repeated system prompts skip redundant prefill compute. "
            "Hit-inert EAGLE draft groups use sliding windows and should be exempted from retention pinning to avoid churn. "
            "Always answer with a single short phrase.\n"
        )
        bank = [
            ("a1", ctx_a, "What does PagedAttention partition KV-cache into?", ("block",)),
            ("a2", ctx_a, "What does Sliding Window Attention keep active?", ("recent", "w tokens")),
            ("a3", ctx_a, "What retains the full prefix?", ("full",)),
            ("a4", ctx_a, "What maps logical blocks to physical blocks?", ("table",)),
            ("b1", ctx_b, "What does Automatic Prefix Caching hash?", ("block", "token")),
            ("b2", ctx_b, "What do repeated system prompts skip?", ("prefill", "compute")),
            ("b3", ctx_b, "What should hit-inert EAGLE draft groups be exempted from?", ("retention", "pin")),
            ("b4", ctx_b, "Why exempt hit-inert draft groups?", ("churn", "evict", "avoid")),
        ]

        agg: dict[str, dict[str, Any]] = {
            m: {
                "wall_ms": [],
                "pe_ms": [],
                "tps": [],
                "pe_tok": 0,
                "correct": 0,
                "total": 0,
                "peak_heap_kb": 0.0,
                "peak_rss_mb": 0.0,
                "sim_hits": [],
                "sim_ms": [],
                "sim_violations": 0,
                "sim_leaks": 0,
            }
            for m in ("baseline_unshared", "ollama_native_shared", "mempilot_coordinated")
        }

        for seed in args.seeds:
            rng = random.Random(seed)
            items = [bank[i % len(bank)] for i in range(args.per_seed)]
            rng.shuffle(items)
            modes = ["baseline_unshared", "ollama_native_shared", "mempilot_coordinated"]
            rng.shuffle(modes)

            for mode in modes:
                tracemalloc.start()
                d = agg[mode]
                if mode == "mempilot_coordinated":
                    # Group by prefix context hash via MemPilot coordinator + FairScheduler, then execute on Ollama.
                    specs = []
                    prompt_map: dict[str, tuple[str, tuple[str, ...]]] = {}
                    for idx, (qid, ctx, q, kws) in enumerate(items):
                        rid = f"mp-s{seed}-{idx}-{qid}"
                        ctx_toks = tuple(abs(hash(w)) % 10000 for w in ctx.split())
                        q_toks = tuple(abs(hash(w)) % 10000 + 10000 for w in q.split())
                        specs.append(RequestSpec(rid, ctx_toks + q_toks, decode_tokens=1, arrival_tick=0, priority=1 if ctx is ctx_a else 2))
                        prompt_map[rid] = (f"{ctx}Question: {q}", kws)
                    sim = KVSimulator(EngineConfig(total_blocks=256, policy_mode=PolicyMode.FINE_GRAINED_ADAPTIVE))
                    sim_res = sim.run(specs, workload_name=f"real_s{seed}")
                    d["sim_hits"].append(sim_res.metrics.prefix_hit_rate_pct)
                    d["sim_ms"].append(sim_res.metrics.wall_time_ms)
                    d["sim_violations"] += sim_res.metrics.oracle_violations
                    d["sim_leaks"] += sim_res.metrics.leaked_blocks
                    # Execute in scheduler admission order (grouped by priority/prefix affinity).
                    ordered_reqs = sorted(sim_res.requests, key=lambda r: (r.admitted_tick or 0, r.spec.priority))
                    for rstate in ordered_reqs:
                        prompt, kws = prompt_map[rstate.spec.request_id]
                        resp = backend.generate(BackendRequest(rstate.spec.request_id, prompt, max_tokens=args.max_tokens))
                        d["wall_ms"].append(resp.latency_ms)
                        d["pe_ms"].append(resp.prompt_eval_duration_ms)
                        if resp.tokens_per_sec > 0:
                            d["tps"].append(resp.tokens_per_sec)
                        d["pe_tok"] += resp.prompt_tokens
                        d["total"] += 1
                        if any(k in resp.text.lower() for k in kws):
                            d["correct"] += 1
                else:
                    for idx, (qid, ctx, q, kws) in enumerate(items):
                        rid = f"{mode[:4]}-s{seed}-{idx}-{qid}"
                        prompt = (
                            f"Session {seed}-{idx} salt {seed * 1009 + idx}: {ctx}Question: {q}"
                            if mode == "baseline_unshared"
                            else f"{ctx}Question: {q}"
                        )
                        resp = backend.generate(BackendRequest(rid, prompt, max_tokens=args.max_tokens))
                        d["wall_ms"].append(resp.latency_ms)
                        d["pe_ms"].append(resp.prompt_eval_duration_ms)
                        if resp.tokens_per_sec > 0:
                            d["tps"].append(resp.tokens_per_sec)
                        d["pe_tok"] += resp.prompt_tokens
                        d["total"] += 1
                        if any(k in resp.text.lower() for k in kws):
                            d["correct"] += 1
                _, peak_b = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                d["peak_heap_kb"] = max(d["peak_heap_kb"], round(peak_b / 1024.0, 2))
                d["peak_rss_mb"] = max(d["peak_rss_mb"], _get_rss_mb())

        summary = {}
        for mode, d in agg.items():
            row: dict[str, object] = {
                "requests": d["total"],
                "correct": f"{d['correct']}/{d['total']}",
                "p50_wall_ms": _pct(d["wall_ms"], 50),
                "p95_wall_ms": _pct(d["wall_ms"], 95),
                "avg_wall_ms": round(sum(d["wall_ms"]) / max(1, len(d["wall_ms"])), 2),
                "p50_prompt_eval_ms": _pct(d["pe_ms"], 50),
                "p95_prompt_eval_ms": _pct(d["pe_ms"], 95),
                "total_prompt_eval_tokens": d["pe_tok"],
                "p50_decode_tps": _pct(d["tps"], 50),
                "p95_decode_tps": _pct(d["tps"], 95),
                "avg_decode_tps": round(sum(d["tps"]) / max(1, len(d["tps"])), 2),
                "python_peak_heap_kb": d["peak_heap_kb"],
                "process_rss_mb": d["peak_rss_mb"],
            }
            if mode == "mempilot_coordinated":
                row["sim_avg_hit_rate_pct"] = round(sum(d["sim_hits"]) / max(1, len(d["sim_hits"])), 2)
                row["sim_avg_wall_ms"] = round(sum(d["sim_ms"]) / max(1, len(d["sim_ms"])), 2)
                row["sim_oracle_violations"] = d["sim_violations"]
                row["sim_leaked_blocks"] = d["sim_leaks"]
            summary[mode] = row

        print(
            json.dumps(
                {
                    "model": args.model,
                    "seeds": args.seeds,
                    "requests_per_mode": len(args.seeds) * args.per_seed,
                    "warmup_wall_ms": warmup.latency_ms,
                    "results": summary,
                },
                indent=2,
            )
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
