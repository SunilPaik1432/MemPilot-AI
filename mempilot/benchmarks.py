"""Reproducible multi-seed workloads and 5-way ablation benchmarks."""

from __future__ import annotations

import math
import random
import statistics
import tracemalloc
from dataclasses import asdict
from typing import Any

from .config import EngineConfig, KVGroupConfig, KVGroupType, PolicyMode
from .models import RequestSpec
from .simulator import KVSimulator


def make_aligned_prefix_workload(seed: int = 42, count: int = 24) -> list[RequestSpec]:
    """Shared system prefix aligned exactly to block_size=16 (48 tokens)."""
    rng = random.Random(seed)
    shared = tuple(100 + i for i in range(48))
    return [
        RequestSpec(f"aligned-{i}", shared + tuple(rng.randint(2000, 9000) for _ in range(rng.randint(8, 24))), 3, i // 2)
        for i in range(count)
    ]


def make_unaligned_shared_prefix_workload(seed: int = 42, count: int = 24) -> list[RequestSpec]:
    """Shared system prefix unaligned to block_size=16 (44 tokens)."""
    rng = random.Random(seed)
    shared = tuple(1000 + i for i in range(44))
    return [
        RequestSpec(
            f"unaligned-{i}",
            shared + tuple(rng.randint(2000, 9999) for _ in range(rng.randint(8, 24))),
            3,
            i // 2,
            priority=1 + (i % 2),
        )
        for i in range(count)
    ]


def make_swa_boundary_workload(seed: int = 42, count: int = 24) -> list[RequestSpec]:
    """Prompts crossing the sliding-window boundary (window=32, prompts 28..76)."""
    rng = random.Random(seed)
    prefixes = [tuple(300 + i for i in range(n)) for n in (28, 32, 36, 48, 52)]
    return [
        RequestSpec(
            f"swab-{i}",
            rng.choice(prefixes) + tuple(rng.randint(4000, 9000) for _ in range(rng.randint(8, 20))),
            2,
            i // 2,
        )
        for i in range(count)
    ]


def make_hybrid_draft_pressure_workload(seed: int = 7, count: int = 30) -> list[RequestSpec]:
    """Shared FULL_ATTN prefix under heavy draft-group noise and small pool pressure."""
    rng = random.Random(seed)
    hot_prefix = tuple(500 + i for i in range(36))
    specs: list[RequestSpec] = []
    for i in range(count):
        if i % 3 == 0:
            tokens = hot_prefix + tuple(rng.randint(1000, 1999) for _ in range(16))
        else:
            tokens = tuple(rng.randint(3000, 9999) for _ in range(rng.randint(28, 52)))
        specs.append(
            RequestSpec(f"hybrid-{i}", tokens, 2, i, cancel_at_step=1 if (i % 10 == 5) else None)
        )
    return specs


def make_low_memory_pressure_workload(seed: int = 42, count: int = 32) -> list[RequestSpec]:
    rng = random.Random(seed)
    shared = tuple(700 + i for i in range(40))
    return [
        RequestSpec(
            f"lowmem-{i}",
            (shared if i % 2 == 0 else ()) + tuple(rng.randint(1000, 9000) for _ in range(rng.randint(16, 40))),
            3,
            i // 3,
        )
        for i in range(count)
    ]


def make_long_context_workload(seed: int = 42, count: int = 12) -> list[RequestSpec]:
    rng = random.Random(seed)
    shared = tuple(800 + i for i in range(108))  # 6 full + 12 partial
    return [
        RequestSpec(f"long-{i}", shared + tuple(rng.randint(2000, 9000) for _ in range(rng.randint(16, 48))), 2, i)
        for i in range(count)
    ]


def make_duplicate_workload(seed: int = 42, count: int = 24) -> list[RequestSpec]:
    p1 = tuple(10 + i for i in range(44))
    p2 = tuple(200 + i for i in range(36))
    return [
        RequestSpec(f"dup-{i}", p1 if i % 2 == 0 else p2, 2, i // 2)
        for i in range(count)
    ]


def make_cancellation_workload(seed: int = 42, count: int = 24) -> list[RequestSpec]:
    rng = random.Random(seed)
    shared = tuple(900 + i for i in range(44))
    return [
        RequestSpec(
            f"cancel-{i}",
            shared + tuple(rng.randint(2000, 9000) for _ in range(16)),
            4,
            i // 2,
            cancel_at_step=1 if i % 2 == 0 else None,
        )
        for i in range(count)
    ]


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return float(s[idx])


def _agg(vals: list[float]) -> dict[str, float]:
    return {
        "median": round(float(statistics.median(vals)), 2),
        "p95": round(_p95(vals), 2),
        "worst": round(float(max(vals)), 2),
        "min": round(float(min(vals)), 2),
    }


def run_comparison(seed: int = 42) -> list[dict[str, Any]]:
    """Quick single-seed comparison for CLI verify/bench backwards compatibility."""
    workloads = [
        ("unaligned_shared_prefix", make_unaligned_shared_prefix_workload(seed=seed), False, 192),
        ("hybrid_draft_pressure", make_hybrid_draft_pressure_workload(seed=seed), True, 96),
    ]
    rows: list[dict[str, Any]] = []
    for name, specs, with_draft, pool_blocks in workloads:
        groups = (
            KVGroupConfig("full_0", KVGroupType.FULL_ATTN, window_size=None, bytes_per_token=128),
            KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=32, bytes_per_token=64),
        )
        if with_draft:
            groups = groups + (
                KVGroupConfig("draft_0", KVGroupType.HIT_INERT_DRAFT, window_size=16, bytes_per_token=32),
            )
        for mode in (
            PolicyMode.BASELINE,
            PolicyMode.FINE_GRAINED,
            PolicyMode.RETENTION_ONLY,
            PolicyMode.FINE_GRAINED_RETENTION,
            PolicyMode.FINE_GRAINED_ADAPTIVE,
        ):
            cfg = EngineConfig(
                total_blocks=pool_blocks,
                block_size=16,
                prefix_match_unit=4,
                policy_mode=mode,
                enable_retention_policy=(
                    mode in (PolicyMode.FINE_GRAINED_RETENTION, PolicyMode.FINE_GRAINED_ADAPTIVE, PolicyMode.RETENTION_ONLY)
                ),
                kv_groups=groups,
            )
            res = KVSimulator(cfg).run(specs, workload_name=name)
            d = asdict(res.metrics)
            d["prefix_hit_rate_pct"] = res.metrics.prefix_hit_rate_pct
            rows.append(d)
    return rows


def run_multiseed_ablation(seeds: tuple[int, ...] = (1, 7, 42, 99, 123)) -> list[dict[str, Any]]:
    """Run all 8 scenarios across multiple seeds and all 5 ablation policies."""
    suite = [
        ("aligned_prefix", make_aligned_prefix_workload, False, 192),
        ("unaligned_shared_prefix", make_unaligned_shared_prefix_workload, False, 192),
        ("swa_boundary", make_swa_boundary_workload, False, 192),
        ("mixed_kv_groups", make_hybrid_draft_pressure_workload, True, 96),
        ("low_memory_pressure", make_low_memory_pressure_workload, True, 48),
        ("long_context", make_long_context_workload, False, 256),
        ("duplicate_requests", make_duplicate_workload, False, 128),
        ("cancellation_burst", make_cancellation_workload, False, 128),
    ]
    modes = (
        PolicyMode.BASELINE,
        PolicyMode.FINE_GRAINED,
        PolicyMode.RETENTION_ONLY,
        PolicyMode.FINE_GRAINED_RETENTION,
        PolicyMode.FINE_GRAINED_ADAPTIVE,
    )
    summary: list[dict[str, Any]] = []

    for name, factory, with_draft, pool_blocks in suite:
        groups = (
            KVGroupConfig("full_0", KVGroupType.FULL_ATTN, window_size=None, bytes_per_token=128),
            KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=32, bytes_per_token=64),
        )
        if with_draft:
            groups = groups + (
                KVGroupConfig("draft_0", KVGroupType.HIT_INERT_DRAFT, window_size=16, bytes_per_token=32),
            )
        for mode in modes:
            hit_rates: list[float] = []
            prefills: list[float] = []
            peaks: list[float] = []
            evictions: list[float] = []
            full_evs: list[float] = []
            walls: list[float] = []
            heap_kbs: list[float] = []
            oracle_viols = 0
            leaks = 0

            for seed in seeds:
                specs = factory(seed=seed)
                cfg = EngineConfig(
                    total_blocks=pool_blocks,
                    block_size=16,
                    prefix_match_unit=4,
                    policy_mode=mode,
                    enable_retention_policy=(
                        mode
                        in (
                            PolicyMode.FINE_GRAINED_RETENTION,
                            PolicyMode.FINE_GRAINED_ADAPTIVE,
                            PolicyMode.RETENTION_ONLY,
                        )
                    ),
                    kv_groups=groups,
                )
                tracemalloc.start()
                res = KVSimulator(cfg).run(specs, workload_name=name)
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                m = res.metrics
                hit_rates.append(m.prefix_hit_rate_pct)
                prefills.append(float(m.total_computed_prefill_tokens))
                peaks.append(float(m.peak_used_blocks))
                evictions.append(float(m.evictions))
                full_evs.append(float(m.full_evictions))
                walls.append(m.wall_time_ms)
                heap_kbs.append(peak_bytes / 1024.0)
                oracle_viols += m.oracle_violations
                leaks += m.leaked_blocks

            summary.append(
                {
                    "workload": name,
                    "policy": mode.value,
                    "hit_pct": _agg(hit_rates),
                    "prefill": _agg(prefills),
                    "peak_blocks": _agg(peaks),
                    "evictions": _agg(evictions),
                    "full_evictions": _agg(full_evs),
                    "wall_ms": _agg(walls),
                    "heap_kb": _agg(heap_kbs),
                    "oracle_violations": oracle_viols,
                    "leaked_blocks": leaks,
                }
            )
    return summary


def format_comparison_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Workload | Policy | Hit % | Partial Tok | Computed Prefill | Stale Rej | Oracle Viol | Leaked | Peak Blks | Evictions (F/S/D) | p95 Lat |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['workload_name']} | {r['policy_mode']} | {r['prefix_hit_rate_pct']:.2f}% "
            f"| {r['partial_hit_tokens']} | {r['total_computed_prefill_tokens']} "
            f"| {r['stale_hits_rejected']} | {r['oracle_violations']} | {r['leaked_blocks']} "
            f"| {r['peak_used_blocks']}/{r['total_blocks']} "
            f"| {r['evictions']} ({r['full_evictions']}/{r['swa_evictions']}/{r['draft_evictions']}) "
            f"| {r['p95_latency_ticks']:.1f} |"
        )
    return "\n".join(lines)


def format_ablation_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Workload | Policy | Hit% med (min/p95) | Prefill med | Peak Blk med | Evict med (p95/max) | Full Ev med | Wall ms med | Heap KB med | Viol | Leak |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['workload']} | {r['policy']} "
            f"| {r['hit_pct']['median']:.2f}% ({r['hit_pct']['min']:.1f}/{r['hit_pct']['p95']:.1f}) "
            f"| {r['prefill']['median']:.0f} "
            f"| {r['peak_blocks']['median']:.0f} "
            f"| {r['evictions']['median']:.0f} ({r['evictions']['p95']:.0f}/{r['evictions']['worst']:.0f}) "
            f"| {r['full_evictions']['median']:.0f} "
            f"| {r['wall_ms']['median']:.2f} "
            f"| {r['heap_kb']['median']:.1f} "
            f"| {r['oracle_violations']} | {r['leaked_blocks']} |"
        )
    return "\n".join(lines)
