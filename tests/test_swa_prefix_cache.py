"""Tests for #53786 semantics: boundary alignment, partial hits, SWA window, stale rejection."""

from __future__ import annotations

import unittest

from mempilot.allocator import BlockAllocator
from mempilot.config import NULL_BLOCK_ID, EngineConfig, KVGroupConfig, KVGroupType, PolicyMode
from mempilot.oracle import CorrectnessOracle
from mempilot.prefix_cache import PrefixCacheCoordinator


class TestFineGrainedSWAPrefixCache(unittest.TestCase):
    def _make_setup(self, mode: PolicyMode, window_size: int = 32, total_blocks: int = 64):
        cfg = EngineConfig(
            total_blocks=total_blocks,
            block_size=16,
            prefix_match_unit=4,
            policy_mode=mode,
            kv_groups=(
                KVGroupConfig("full_0", KVGroupType.FULL_ATTN, window_size=None),
                KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=window_size),
            ),
        )
        alloc = BlockAllocator(cfg.total_blocks, cfg.block_size)
        cache = PrefixCacheCoordinator(cfg, alloc)
        oracle = CorrectnessOracle(cfg)
        return cfg, alloc, cache, oracle

    def _populate(self, cfg, alloc, cache, tokens: tuple[int, ...], tick: int = 0) -> dict[str, list[int]]:
        n_blocks = (len(tokens) + cfg.block_size - 1) // cfg.block_size
        tables: dict[str, list[int]] = {}
        for grp in cfg.kv_groups:
            bids = [alloc.alloc_block(grp.group_id, grp.group_type) for _ in range(n_blocks)]
            tables[grp.group_id] = bids
        cache.register_request_prefix(tokens, tables, tick)
        # Release active refs so blocks remain cached/evictable.
        for bids in tables.values():
            alloc.release_many(bids)
        return tables

    def test_baseline_drops_partial_tail_fine_grained_hits_it(self) -> None:
        shared = tuple(range(100, 144))  # 44 tokens = 2 full (32) + 12 partial
        query = shared + (999, 998, 997, 996)

        cfg_b, alloc_b, cache_b, oracle_b = self._make_setup(PolicyMode.BASELINE)
        self._populate(cfg_b, alloc_b, cache_b, shared)
        hit_b, map_b, is_partial_b = cache_b.find_coordinated_hit(query)
        self.assertEqual(hit_b, 32)
        self.assertFalse(is_partial_b)
        for gid, res in map_b.items():
            self.assertTrue(oracle_b.verify_hit(alloc_b, gid, query, res.hit_tokens, res.block_ids))

        cfg_f, alloc_f, cache_f, oracle_f = self._make_setup(PolicyMode.FINE_GRAINED)
        self._populate(cfg_f, alloc_f, cache_f, shared)
        hit_f, map_f, is_partial_f = cache_f.find_coordinated_hit(query)
        self.assertEqual(hit_f, 44)
        self.assertTrue(is_partial_f)
        for gid, res in map_f.items():
            self.assertTrue(oracle_f.verify_hit(alloc_f, gid, query, res.hit_tokens, res.block_ids))

    def test_swa_null_padding_before_window_start(self) -> None:
        # 52 tokens = 3 full (48) + 4 partial; window_size=32 => win_start=20 => block 0 is outside window.
        tokens = tuple(range(200, 252))
        query = tokens + (777, 778, 779, 780)
        cfg, alloc, cache, oracle = self._make_setup(PolicyMode.FINE_GRAINED, window_size=32)
        self._populate(cfg, alloc, cache, tokens)
        hit, hit_map, is_partial = cache.find_coordinated_hit(query)
        self.assertEqual(hit, 52)
        self.assertTrue(is_partial)
        swa_ids = hit_map["swa_0"].block_ids
        self.assertEqual(swa_ids[0], NULL_BLOCK_ID)
        self.assertNotEqual(swa_ids[1], NULL_BLOCK_ID)
        self.assertTrue(oracle.verify_hit(alloc, "swa_0", query, hit, swa_ids))
        self.assertTrue(oracle.verify_hit(alloc, "full_0", query, hit, hit_map["full_0"].block_ids))

    def test_evicted_interior_block_rejects_stale_partial_hit(self) -> None:
        # 44 tokens = block 0 [0:16], block 1 [16:32], partial block 2 [32:44]
        # Window size = 32 covers [12:44], so block 1 is an interior required block.
        tokens = tuple(range(300, 344))
        query = tokens + (501, 502, 503, 504)
        cfg, alloc, cache, oracle = self._make_setup(PolicyMode.FINE_GRAINED, window_size=32)
        tables = self._populate(cfg, alloc, cache, tokens)

        # Manually evict ONLY interior block 1 of SWA while partial endpoint block 2 survives!
        interior_swa_bid = tables["swa_0"][1]
        self.assertTrue(alloc.evict_block_by_id(interior_swa_bid))

        hit, hit_map, is_partial = cache.find_coordinated_hit(query)
        # Interior eviction MUST reject the partial tail [32:44] (no stale read).
        self.assertLess(hit, 44)
        self.assertFalse(is_partial)
        self.assertGreaterEqual(cache.total_stale_rejected, 1)
        for gid, res in hit_map.items():
            self.assertTrue(oracle.verify_hit(alloc, gid, query, res.hit_tokens, res.block_ids))
        self.assertEqual(len(oracle.violations), 0)

    def test_group_isolation_no_cross_group_hit(self) -> None:
        tokens = tuple(range(400, 440))
        cfg, alloc, cache, oracle = self._make_setup(PolicyMode.FINE_GRAINED)
        # Only populate full_0, never swa_0.
        bids = [alloc.alloc_block("full_0", KVGroupType.FULL_ATTN) for _ in range(3)]
        cache.groups["full_0"].register_blocks(alloc, tokens, bids, tick=0)
        alloc.release_many(bids)
        hit, _, _ = cache.find_coordinated_hit(tokens + (1, 2, 3, 4))
        self.assertEqual(hit, 0)
        self.assertEqual(len(oracle.violations), 0)


if __name__ == "__main__":
    unittest.main()
