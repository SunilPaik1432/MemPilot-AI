"""Integration, starvation, fragmentation, and property-based invariant tests."""

from __future__ import annotations

import random
import unittest

from mempilot.benchmarks import run_comparison
from mempilot.config import EngineConfig, KVGroupConfig, KVGroupType, PolicyMode
from mempilot.models import RequestSpec, RequestStatus
from mempilot.simulator import KVSimulator


class TestSimulationAndProperties(unittest.TestCase):
    def test_baseline_vs_fine_grained_comparison(self) -> None:
        rows = run_comparison(seed=42)
        by_key = {(r["workload_name"], r["policy_mode"]): r for r in rows}

        for r in rows:
            self.assertEqual(r["oracle_violations"], 0, f"Oracle violation in {r}")
            self.assertEqual(r["leaked_blocks"], 0, f"Block leak in {r}")

        base = by_key[("unaligned_shared_prefix", "baseline")]
        fine = by_key[("unaligned_shared_prefix", "fine_grained")]
        self.assertGreater(fine["prefix_hit_rate_pct"], base["prefix_hit_rate_pct"])
        self.assertGreater(fine["partial_hit_tokens"], 0)
        self.assertEqual(base["partial_hit_tokens"], 0)
        self.assertLess(fine["total_computed_prefill_tokens"], base["total_computed_prefill_tokens"])

    def test_starvation_prevention_with_aging(self) -> None:
        cfg = EngineConfig(
            total_blocks=128,
            block_size=16,
            max_active_requests=1,
            aging_ticks=2,
            policy_mode=PolicyMode.FINE_GRAINED,
        )
        specs = [
            RequestSpec("low-0", tuple(range(16)), decode_tokens=2, arrival_tick=0, priority=0),
        ]
        # Stream of higher-priority requests arriving every tick.
        for i in range(1, 12):
            specs.append(
                RequestSpec(f"high-{i}", tuple(range(100 + i, 116 + i)), decode_tokens=2, arrival_tick=i, priority=2)
            )
        res = KVSimulator(cfg).run(specs, workload_name="starvation")
        low = next(r for r in res.requests if r.spec.request_id == "low-0")
        self.assertEqual(low.status, RequestStatus.COMPLETED)
        # Aging guarantees low-0 runs before all high-priority requests finish.
        self.assertIsNotNone(low.admitted_tick)
        self.assertLess(low.admitted_tick, 18)

    def test_cancellation_cleanup_zero_leaks(self) -> None:
        cfg = EngineConfig(total_blocks=32, block_size=16, policy_mode=PolicyMode.FINE_GRAINED)
        specs = [
            RequestSpec(f"c-{i}", tuple(range(i * 10, i * 10 + 44)), decode_tokens=5, arrival_tick=i, cancel_at_step=1)
            for i in range(12)
        ]
        res = KVSimulator(cfg).run(specs, workload_name="cancel")
        self.assertEqual(res.metrics.cancelled_requests, 12)
        self.assertEqual(res.metrics.leaked_blocks, 0)
        self.assertEqual(res.metrics.oracle_violations, 0)

    def test_property_random_workloads_preserve_invariants(self) -> None:
        for seed in range(25):
            rng = random.Random(seed)
            pool = rng.choice([24, 36, 64])
            mode = rng.choice([PolicyMode.BASELINE, PolicyMode.FINE_GRAINED, PolicyMode.FINE_GRAINED_RETENTION])
            cfg = EngineConfig(
                total_blocks=pool,
                block_size=16,
                prefix_match_unit=4,
                policy_mode=mode,
                enable_retention_policy=(mode == PolicyMode.FINE_GRAINED_RETENTION),
                max_active_requests=rng.randint(2, 6),
                kv_groups=(
                    KVGroupConfig("full_0", KVGroupType.FULL_ATTN, window_size=None),
                    KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=rng.choice([16, 32])),
                    KVGroupConfig("draft_0", KVGroupType.HIT_INERT_DRAFT, window_size=16),
                ),
            )
            shared_prefixes = [tuple(rng.randint(1, 50) for _ in range(rng.choice([20, 32, 44]))) for _ in range(3)]
            specs: list[RequestSpec] = []
            for i in range(20):
                base = rng.choice(shared_prefixes) if rng.random() < 0.7 else ()
                tail = tuple(rng.randint(51, 200) for _ in range(rng.randint(6, 28)))
                specs.append(
                    RequestSpec(
                        request_id=f"s{seed}-r{i}",
                        prompt_tokens=base + tail,
                        decode_tokens=rng.randint(1, 4),
                        arrival_tick=rng.randint(0, 12),
                        cancel_at_step=rng.choice([None, None, None, 1]),
                        priority=rng.randint(0, 3),
                    )
                )
            res = KVSimulator(cfg).run(specs, workload_name=f"prop-{seed}")
            self.assertEqual(res.metrics.oracle_violations, 0, f"seed={seed} mode={mode}")
            self.assertEqual(res.metrics.leaked_blocks, 0, f"seed={seed} mode={mode}")
            self.assertLessEqual(res.metrics.peak_used_blocks, pool)


if __name__ == "__main__":
    unittest.main()
