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

    return 2


if __name__ == "__main__":
    sys.exit(main())
