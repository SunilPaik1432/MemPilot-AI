"""Unit tests for allocator, transactional rollback, eviction, and estimator."""

from __future__ import annotations

import unittest

from mempilot.allocator import BlockAllocator, OutOfMemoryError
from mempilot.config import EngineConfig, KVGroupConfig, KVGroupType
from mempilot.estimator import MemoryEstimator
from mempilot.eviction import GroupRetentionEviction
from mempilot.models import Block


class TestAllocatorAndEstimator(unittest.TestCase):
    def test_transactional_rollback_restores_pool(self) -> None:
        alloc = BlockAllocator(total_blocks=4, block_size=16)
        tx = alloc.begin_tx()
        alloc.alloc_block("full_0", KVGroupType.FULL_ATTN, tx=tx)
        alloc.alloc_block("full_0", KVGroupType.FULL_ATTN, tx=tx)
        self.assertEqual(alloc.free_count, 2)
        alloc.rollback_tx(tx)
        self.assertEqual(alloc.free_count, 4)
        self.assertEqual(alloc.active_count, 0)
        self.assertEqual(alloc.rollbacks, 1)
        alloc.assert_invariants()

    def test_oom_triggers_rollback_no_leak(self) -> None:
        alloc = BlockAllocator(total_blocks=2, block_size=16)
        tx = alloc.begin_tx()
        try:
            alloc.alloc_block("full_0", KVGroupType.FULL_ATTN, tx=tx)
            alloc.alloc_block("full_0", KVGroupType.FULL_ATTN, tx=tx)
            with self.assertRaises(OutOfMemoryError):
                alloc.alloc_block("full_0", KVGroupType.FULL_ATTN, tx=tx)
        finally:
            alloc.rollback_tx(tx)
        self.assertEqual(alloc.free_count, 2)
        self.assertEqual(alloc.active_count, 0)
        self.assertEqual(alloc.allocation_failures, 1)
        alloc.assert_invariants()

    def test_double_release_raises(self) -> None:
        alloc = BlockAllocator(total_blocks=2, block_size=16)
        bid = alloc.alloc_block("full_0", KVGroupType.FULL_ATTN)
        alloc.release_block(bid)
        with self.assertRaises(RuntimeError):
            alloc.release_block(bid)

    def test_group_retention_evicts_draft_before_full(self) -> None:
        policy = GroupRetentionEviction()
        b_full = Block(block_id=0, group_id="full_0", group_type=KVGroupType.FULL_ATTN, prefix_key="f", last_access_tick=1, hit_count=3)
        b_swa = Block(block_id=1, group_id="swa_0", group_type=KVGroupType.SLIDING_WINDOW, prefix_key="s", last_access_tick=5)
        b_draft = Block(block_id=2, group_id="draft_0", group_type=KVGroupType.HIT_INERT_DRAFT, prefix_key="d", last_access_tick=9)
        victim = policy.select_victim([b_full, b_swa, b_draft], tick=10)
        self.assertIsNotNone(victim)
        self.assertEqual(victim.block_id, 2)
        victim2 = policy.select_victim([b_full, b_swa], tick=10)
        self.assertIsNotNone(victim2)
        self.assertEqual(victim2.block_id, 1)

    def test_estimator_caps_swa_at_window(self) -> None:
        cfg = EngineConfig(
            total_blocks=100,
            block_size=16,
            kv_groups=(
                KVGroupConfig("full_0", KVGroupType.FULL_ATTN),
                KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=32),
            ),
        )
        est = MemoryEstimator(cfg)
        # 128 tokens => full needs 8 blocks, SWA capped at 32 tokens = 2 blocks.
        self.assertEqual(est.estimate_request_blocks(128, 0), 10)
        self.assertFalse(est.can_admit(128, 0, available_blocks=11))  # headroom=2
        self.assertTrue(est.can_admit(128, 0, available_blocks=12))


if __name__ == "__main__":
    unittest.main()
