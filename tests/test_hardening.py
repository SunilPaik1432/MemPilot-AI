"""Phase 3 hardening tests: fault injection, oracle rejection, randomized & stress."""

from __future__ import annotations

import random
import tracemalloc
import unittest

from mempilot.allocator import BlockAllocator
from mempilot.config import EngineConfig, KVGroupConfig, KVGroupType, PolicyMode
from mempilot.eviction import AdaptiveRetentionEviction
from mempilot.models import Block, RequestSpec
from mempilot.oracle import CorrectnessOracle
from mempilot.simulator import KVSimulator


class TestHardeningAndStress(unittest.TestCase):
    def test_adaptive_retention_does_not_pin_cold_full_blocks(self) -> None:
        policy = AdaptiveRetentionEviction()
        cold_full = Block(block_id=0, group_id="full_0", group_type=KVGroupType.FULL_ATTN, prefix_key="cf", last_access_tick=1, hit_count=0)
        hot_full = Block(block_id=1, group_id="full_0", group_type=KVGroupType.FULL_ATTN, prefix_key="hf", last_access_tick=2, hit_count=3)
        newer_draft = Block(block_id=2, group_id="draft_0", group_type=KVGroupType.HIT_INERT_DRAFT, prefix_key="d", last_access_tick=5, hit_count=0)

        # Cold one-shot FULL_ATTN competes on LRU with draft -> cold_full evicted before hot_full!
        v1 = policy.select_victim([cold_full, hot_full, newer_draft], tick=6)
        self.assertEqual(v1.block_id, 0)
        v2 = policy.select_victim([hot_full, newer_draft], tick=6)
        self.assertEqual(v2.block_id, 2)

    def test_oracle_rejects_corrupted_free_block_and_wrong_group(self) -> None:
        cfg = EngineConfig(
            total_blocks=8,
            block_size=16,
            policy_mode=PolicyMode.FINE_GRAINED,
            kv_groups=(
                KVGroupConfig("full_0", KVGroupType.FULL_ATTN),
                KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=32),
            ),
        )
        alloc = BlockAllocator(cfg.total_blocks, cfg.block_size)
        oracle = CorrectnessOracle(cfg)

        # Free block reference must be rejected.
        self.assertFalse(oracle.verify_hit(alloc, "full_0", tuple(range(16)), 16, [0]))

        # Cross-group block ownership must be rejected.
        bid = alloc.alloc_block("swa_0", KVGroupType.SLIDING_WINDOW)
        alloc.blocks[bid].token_hashes = tuple(range(16))
        self.assertFalse(oracle.verify_hit(alloc, "full_0", tuple(range(16)), 16, [bid]))
        self.assertGreaterEqual(len(oracle.violations), 2)

    def test_randomized_property_50_seeds_all_policies(self) -> None:
        for seed in range(50):
            rng = random.Random(1000 + seed)
            mode = rng.choice(list(PolicyMode))
            pool = rng.choice([28, 40, 64])
            cfg = EngineConfig(
                total_blocks=pool,
                block_size=16,
                prefix_match_unit=4,
                policy_mode=mode,
                enable_retention_policy=(
                    mode in (PolicyMode.FINE_GRAINED_RETENTION, PolicyMode.FINE_GRAINED_ADAPTIVE, PolicyMode.RETENTION_ONLY)
                ),
                max_active_requests=rng.randint(2, 6),
                kv_groups=(
                    KVGroupConfig("full_0", KVGroupType.FULL_ATTN),
                    KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=rng.choice([16, 32])),
                    KVGroupConfig("draft_0", KVGroupType.HIT_INERT_DRAFT, window_size=16),
                ),
            )
            shared = [tuple(rng.randint(1, 30) for _ in range(rng.choice([20, 36, 44]))) for _ in range(3)]
            specs = [
                RequestSpec(
                    f"p-{seed}-{i}",
                    (rng.choice(shared) if rng.random() < 0.6 else ()) + tuple(rng.randint(40, 200) for _ in range(rng.randint(8, 24))),
                    rng.randint(1, 3),
                    rng.randint(0, 12),
                    cancel_at_step=rng.choice([None, None, 1]),
                    priority=rng.randint(0, 2),
                )
                for i in range(18)
            ]
            res = KVSimulator(cfg).run(specs, workload_name=f"prop50-{seed}")
            self.assertEqual(res.metrics.oracle_violations, 0, f"seed={seed} mode={mode}")
            self.assertEqual(res.metrics.leaked_blocks, 0, f"seed={seed} mode={mode}")
            self.assertLessEqual(res.metrics.peak_used_blocks, pool)

    def _run_stress(self, count: int, pool_blocks: int = 128, max_ticks: int = 20000) -> None:
        rng = random.Random(2026)
        shared = tuple(1000 + i for i in range(44))
        specs = [
            RequestSpec(
                f"st-{i}",
                shared + tuple(rng.randint(2000, 9999) for _ in range(rng.randint(4, 16))),
                decode_tokens=1,
                arrival_tick=i,
                cancel_at_step=1 if (i % 25 == 10) else None,
            )
            for i in range(count)
        ]
        cfg = EngineConfig(
            total_blocks=pool_blocks,
            block_size=16,
            prefix_match_unit=4,
            policy_mode=PolicyMode.FINE_GRAINED_ADAPTIVE,
            enable_retention_policy=True,
        )
        tracemalloc.start()
        res = KVSimulator(cfg).run(specs, workload_name=f"stress-{count}", max_ticks=max_ticks)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertEqual(res.metrics.oracle_violations, 0)
        self.assertEqual(res.metrics.leaked_blocks, 0)
        self.assertEqual(res.metrics.completed_requests + res.metrics.cancelled_requests + res.metrics.failed_requests, count)
        # Keep memory well bounded (< 32 MB even for 10k requests).
        self.assertLess(peak_bytes / (1024 * 1024), 32.0)

    def test_stress_100(self) -> None:
        self._run_stress(100)

    def test_stress_1000(self) -> None:
        self._run_stress(1000)

    def test_stress_10000(self) -> None:
        self._run_stress(10000, pool_blocks=160, max_ticks=30000)


if __name__ == "__main__":
    unittest.main()
