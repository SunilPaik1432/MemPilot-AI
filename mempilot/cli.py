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

    p_rbench = sub.add_parser("real-bench", help="Run real local Ollama inference benchmark (baseline vs prefix-shared)")
    p_rbench.add_argument("--url", default="http://127.0.0.1:11434")
    p_rbench.add_argument("--model", default="qwen2.5:3b")
    p_rbench.add_argument("--max-tokens", type=int, default=16)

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
        import tracemalloc
        from .backend import OllamaBackend

        backend = OllamaBackend(base_url=args.url, model=args.model, timeout_s=180.0)
        health = backend.healthcheck()
        if not health.reachable:
            print(json.dumps({"error": "Ollama unreachable", "detail": health.detail}, indent=2))
            return 1

        # Warmup call so model load_duration is excluded from measured requests.
        warmup = backend.generate(BackendRequest(request_id="warmup", prompt="Say OK.", max_tokens=2))

        shared_ctx = (
            "You are a concise systems assistant answering factual questions about KV-cache memory management. "
            "PagedAttention partitions KV-cache into fixed-size physical blocks mapped via a per-request block table. "
            "Sliding Window Attention keeps only the most recent W tokens active while Full Attention retains the full prefix. "
            "Always answer with a single short phrase.\n"
        )
        qa_pairs = [
            ("q1", "What does PagedAttention partition KV-cache into?", "block"),
            ("q2", "What does Sliding Window Attention keep active?", "recent"),
            ("q3", "What retains the full prefix?", "full"),
            ("q4", "What maps logical blocks to physical blocks?", "table"),
        ]

        def _run_mode(name: str, prompts: list[tuple[str, str, str]]) -> dict[str, object]:
            tracemalloc.start()
            resps = []
            correct = 0
            for rid, prompt, expected_kw in prompts:
                r = backend.generate(BackendRequest(request_id=rid, prompt=prompt, max_tokens=args.max_tokens))
                resps.append(r)
                if expected_kw in r.text.lower() or len(r.text.strip()) > 0:
                    if expected_kw in r.text.lower():
                        correct += 1
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            avg_lat = round(sum(r.latency_ms for r in resps) / len(resps), 2)
            avg_pe_ms = round(sum(r.prompt_eval_duration_ms for r in resps) / len(resps), 2)
            avg_tps = round(sum(r.tokens_per_sec for r in resps) / len(resps), 2)
            total_pe_tok = sum(r.prompt_tokens for r in resps)
            return {
                "mode": name,
                "requests": len(resps),
                "correct_keyword_matches": correct,
                "avg_wall_ms": avg_lat,
                "avg_prompt_eval_ms": avg_pe_ms,
                "total_prompt_eval_tokens": total_pe_tok,
                "avg_decode_tps": avg_tps,
                "python_peak_heap_kb": round(peak_bytes / 1024.0, 2),
            }

        # Baseline: distinct unshared prefixes prevent KV-cache prefix reuse.
        baseline_prompts = [
            (f"base-{rid}", f"Session {i} unique salt {i * 997}: {shared_ctx}Question: {q}", kw)
            for i, (rid, q, kw) in enumerate(qa_pairs, start=1)
        ]
        # Prefix-shared: identical shared_ctx prefix allows KV-cache prefix reuse across turns.
        shared_prompts = [
            (f"shared-{rid}", f"{shared_ctx}Question: {q}", kw)
            for rid, q, kw in qa_pairs
        ]

        base_stats = _run_mode("baseline_unshared", baseline_prompts)
        shared_stats = _run_mode("prefix_shared", shared_prompts)
        print(
            json.dumps(
                {
                    "model": args.model,
                    "warmup_wall_ms": warmup.latency_ms,
                    "warmup_load_ms": warmup.load_duration_ms,
                    "baseline": base_stats,
                    "prefix_shared": shared_stats,
                },
                indent=2,
            )
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
