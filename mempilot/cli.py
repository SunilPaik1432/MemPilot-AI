"""Command-line entry point for MemPilot-AI."""

from __future__ import annotations

import argparse
import json
import sys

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

    p_bench = sub.add_parser("bench", help="Compare baseline vs fine-grained vs retention policies")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--json", action="store_true")

    sub.add_parser("verify", help="Run quick invariant & oracle smoke verification")

    args = parser.parse_args(argv)

    if args.command == "sim":
        cfg = EngineConfig(total_blocks=args.blocks, policy_mode=PolicyMode(args.policy))
        specs = make_unaligned_shared_prefix_workload(seed=args.seed, count=args.count)
        res = KVSimulator(cfg).run(specs, workload_name="unaligned_shared_prefix")
        print(json.dumps({"prefix_hit_rate_pct": res.metrics.prefix_hit_rate_pct, **res.metrics.__dict__}, indent=2))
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

    return 2


if __name__ == "__main__":
    sys.exit(main())
