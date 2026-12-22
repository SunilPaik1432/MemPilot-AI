"""Eviction policies: uniform LRU vs. per-KV-group retention (RFC #54661)."""

from __future__ import annotations

from typing import Iterable, Optional

from .config import KVGroupType
from .models import Block


class EvictionPolicy:
    """Selects the next evictable cached block (ref_count == 0)."""

    def select_victim(self, candidates: Iterable[Block], tick: int) -> Optional[Block]:
        raise NotImplementedError


class UniformLRUEviction(EvictionPolicy):
    """Baseline global LRU eviction across all KV-cache groups."""

    def select_victim(self, candidates: Iterable[Block], tick: int) -> Optional[Block]:
        evictable = [b for b in candidates if b.is_evictable]
        if not evictable:
            return None
        return min(evictable, key=lambda b: (b.last_access_tick, b.block_id))


class GroupRetentionEviction(EvictionPolicy):
    """Secondary policy inspired by RFC #54661.

    Protects shared FULL_ATTN prefix blocks from being evicted by hit-inert
    draft sliding-window blocks. Priority order for eviction (lowest first):
    1. HIT_INERT_DRAFT (hit-min exemption: always evictable first)
    2. SLIDING_WINDOW (window-bounded; cheaper to recompute tail)
    3. FULL_ATTN (highest retention; bonus weight for repeated hits)
    """

    _CLASS_RANK = {
        KVGroupType.HIT_INERT_DRAFT: 0,
        KVGroupType.SLIDING_WINDOW: 1,
        KVGroupType.FULL_ATTN: 2,
    }

    def select_victim(self, candidates: Iterable[Block], tick: int) -> Optional[Block]:
        evictable = [b for b in candidates if b.is_evictable]
        if not evictable:
            return None

        def score(block: Block) -> tuple[int, int, int, int]:
            gtype = block.group_type or KVGroupType.SLIDING_WINDOW
            rank = self._CLASS_RANK.get(gtype, 1)
            # Inside the same class, protect blocks with hits and recency.
            effective_age = block.last_access_tick + (min(block.hit_count, 8) * 3 if gtype == KVGroupType.FULL_ATTN else 0)
            return (rank, effective_age, block.hit_count, block.block_id)

        return min(evictable, key=score)


class AdaptiveRetentionEviction(EvictionPolicy):
    """Adaptive retention: protects only reused FULL_ATTN blocks (hit_count > 0).

    Fixes the strict-retention pathology where cold one-shot FULL_ATTN blocks stay
    pinned forever and force SWA/draft blocks to thrash in a shrinking remainder.
    """

    _CLASS_RANK = {
        KVGroupType.HIT_INERT_DRAFT: 0,
        KVGroupType.SLIDING_WINDOW: 1,
        KVGroupType.FULL_ATTN: 2,
    }

    def select_victim(self, candidates: Iterable[Block], tick: int) -> Optional[Block]:
        evictable = [b for b in candidates if b.is_evictable]
        if not evictable:
            return None

        def score(block: Block) -> tuple[int, int, int, int]:
            gtype = block.group_type or KVGroupType.SLIDING_WINDOW
            # Only elevate FULL_ATTN when it has proven reuse; otherwise treat cold
            # one-shot FULL_ATTN blocks like normal LRU candidates (rank 0).
            if gtype == KVGroupType.FULL_ATTN and block.hit_count > 0:
                rank = 2
                effective_age = block.last_access_tick + min(block.hit_count, 8) * 3
            elif gtype == KVGroupType.FULL_ATTN:
                rank = 0
                effective_age = block.last_access_tick
            elif gtype == KVGroupType.SLIDING_WINDOW and block.hit_count > 0:
                rank = 1
                effective_age = block.last_access_tick + min(block.hit_count, 4) * 2
            else:
                rank = 0
                effective_age = block.last_access_tick
            return (rank, effective_age, block.hit_count, block.block_id)

        return min(evictable, key=score)
