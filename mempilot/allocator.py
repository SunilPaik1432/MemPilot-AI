"""Paged block allocator with ownership, refcounts, eviction, and transactions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .config import NULL_BLOCK_ID, KVGroupType
from .eviction import EvictionPolicy, UniformLRUEviction
from .models import Block, PoolStats


class OutOfMemoryError(RuntimeError):
    """Raised when the block pool cannot satisfy an allocation even after eviction."""


@dataclass
class AllocationTx:
    """Tracks allocations and refcount increments for atomic rollback."""

    allocated_ids: list[int] = field(default_factory=list)
    incremented_ids: list[int] = field(default_factory=list)
    committed: bool = False
    rolled_back: bool = False


class BlockAllocator:
    """Manages a fixed-size pool of physical KV-cache blocks."""

    def __init__(
        self,
        total_blocks: int,
        block_size: int,
        eviction_policy: Optional[EvictionPolicy] = None,
        on_evict: Optional[Callable[[Block], None]] = None,
    ) -> None:
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.eviction_policy = eviction_policy or UniformLRUEviction()
        self.on_evict = on_evict
        self.blocks: list[Block] = [Block(block_id=i) for i in range(total_blocks)]
        self._free_list: list[int] = list(range(total_blocks - 1, -1, -1))
        self.tick = 0

        self.peak_used_blocks = 0
        self.evictions = 0
        self.full_evictions = 0
        self.swa_evictions = 0
        self.draft_evictions = 0
        self.allocation_failures = 0
        self.rollbacks = 0

    @property
    def free_count(self) -> int:
        return len(self._free_list)

    @property
    def active_count(self) -> int:
        return sum(1 for b in self.blocks if b.ref_count > 0)

    @property
    def evictable_count(self) -> int:
        return sum(1 for b in self.blocks if b.is_evictable)

    @property
    def reclaimable_count(self) -> int:
        return self.free_count + self.evictable_count

    def assert_invariants(self) -> None:
        free_set = set(self._free_list)
        if len(free_set) != len(self._free_list):
            raise AssertionError("Duplicate block IDs in free list.")
        for b in self.blocks:
            if b.ref_count < 0:
                raise AssertionError(f"Negative ref_count on block {b.block_id}.")
            if b.block_id in free_set and not b.is_free:
                raise AssertionError(f"Block {b.block_id} in free list is not clean.")
            if b.block_id not in free_set and b.is_free:
                raise AssertionError(f"Clean free block {b.block_id} missing from free list.")
        active = self.active_count
        evictable = self.evictable_count
        if self.free_count + active + evictable != self.total_blocks:
            raise AssertionError(
                f"Block conservation violated: free={self.free_count} active={active} "
                f"evictable={evictable} total={self.total_blocks}"
            )

    def _record_peak(self) -> None:
        used = self.active_count
        if used > self.peak_used_blocks:
            self.peak_used_blocks = used

    def _evict_one(self) -> bool:
        victim = self.eviction_policy.select_victim(
            (b for b in self.blocks if b.is_evictable), self.tick
        )
        if victim is None:
            return False
        if self.on_evict is not None:
            self.on_evict(victim)
        gtype = victim.group_type
        self.evictions += 1
        if gtype == KVGroupType.FULL_ATTN:
            self.full_evictions += 1
        elif gtype == KVGroupType.SLIDING_WINDOW:
            self.swa_evictions += 1
        elif gtype == KVGroupType.HIT_INERT_DRAFT:
            self.draft_evictions += 1

        victim.group_id = None
        victim.group_type = None
        victim.token_hashes = None
        victim.prefix_key = None
        victim.is_partial = False
        victim.valid_tokens = 0
        victim.hit_count = 0
        victim.eviction_epoch += 1
        self._free_list.append(victim.block_id)
        return True

    def evict_block_by_id(self, block_id: int) -> bool:
        """Manually evict an evictable block (used for fault-injection & #53786 tests)."""
        if block_id < 0 or block_id >= self.total_blocks:
            return False
        blk = self.blocks[block_id]
        if not blk.is_evictable:
            return False
        if self.on_evict is not None:
            self.on_evict(blk)
        self.evictions += 1
        blk.group_id = None
        blk.group_type = None
        blk.token_hashes = None
        blk.prefix_key = None
        blk.is_partial = False
        blk.valid_tokens = 0
        blk.hit_count = 0
        blk.eviction_epoch += 1
        self._free_list.append(blk.block_id)
        return True

    def begin_tx(self) -> AllocationTx:
        return AllocationTx()

    def alloc_block(
        self,
        group_id: str,
        group_type: KVGroupType,
        tx: Optional[AllocationTx] = None,
    ) -> int:
        while not self._free_list:
            if not self._evict_one():
                self.allocation_failures += 1
                raise OutOfMemoryError(f"Pool exhausted ({self.total_blocks} blocks).")
        block_id = self._free_list.pop()
        blk = self.blocks[block_id]
        blk.ref_count = 1
        blk.group_id = group_id
        blk.group_type = group_type
        blk.last_access_tick = self.tick
        if tx is not None:
            tx.allocated_ids.append(block_id)
        self._record_peak()
        return block_id

    def retain_block(
        self,
        block_id: int,
        tx: Optional[AllocationTx] = None,
    ) -> None:
        if block_id == NULL_BLOCK_ID:
            return
        blk = self.blocks[block_id]
        if blk.is_free:
            raise RuntimeError(f"Cannot retain free block {block_id}.")
        blk.ref_count += 1
        blk.last_access_tick = self.tick
        blk.hit_count += 1
        if tx is not None:
            tx.incremented_ids.append(block_id)
        self._record_peak()

    def commit_tx(self, tx: AllocationTx) -> None:
        if tx.rolled_back:
            raise RuntimeError("Cannot commit a rolled-back transaction.")
        tx.committed = True

    def rollback_tx(self, tx: AllocationTx) -> None:
        if tx.committed or tx.rolled_back:
            return
        self.rollbacks += 1
        for bid in reversed(tx.incremented_ids):
            self.release_block(bid)
        for bid in reversed(tx.allocated_ids):
            blk = self.blocks[bid]
            blk.ref_count = max(0, blk.ref_count - 1)
            if blk.ref_count == 0 and blk.prefix_key is None:
                blk.group_id = None
                blk.group_type = None
                blk.token_hashes = None
                blk.is_partial = False
                blk.valid_tokens = 0
                self._free_list.append(bid)
        tx.rolled_back = True

    def release_block(self, block_id: int) -> None:
        if block_id == NULL_BLOCK_ID:
            return
        blk = self.blocks[block_id]
        if blk.ref_count <= 0:
            raise RuntimeError(f"Double-release detected on block {block_id}.")
        blk.ref_count -= 1
        blk.last_access_tick = self.tick
        if blk.ref_count == 0 and blk.prefix_key is None:
            blk.group_id = None
            blk.group_type = None
            blk.token_hashes = None
            blk.is_partial = False
            blk.valid_tokens = 0
            self._free_list.append(block_id)

    def release_many(self, block_ids: list[int]) -> None:
        for bid in block_ids:
            self.release_block(bid)

    def cow_clone_block(
        self,
        block_id: int,
        tx: Optional[AllocationTx] = None,
    ) -> int:
        """Copy-on-write clone when mutating a shared block (ref_count > 1).

        If ref_count == 1, returns block_id in-place. Otherwise allocates a fresh
        block, copies token metadata, and decrements the original ref_count.
        """
        if block_id == NULL_BLOCK_ID:
            raise ValueError("Cannot CoW-clone NULL_BLOCK_ID.")
        src = self.blocks[block_id]
        if src.ref_count <= 0:
            raise RuntimeError(f"Cannot CoW-clone unreferenced block {block_id}.")
        if src.ref_count == 1:
            src.last_access_tick = self.tick
            return block_id

        assert src.group_id is not None and src.group_type is not None
        dst_id = self.alloc_block(src.group_id, src.group_type, tx=tx)
        dst = self.blocks[dst_id]
        dst.token_hashes = src.token_hashes
        dst.valid_tokens = src.valid_tokens
        dst.is_partial = src.is_partial
        self.release_block(block_id)
        return dst_id

    def compact_free_list(self) -> float:
        """Sort free list in descending order to reduce free-list fragmentation.

        Returns the post-compaction external fragmentation ratio.
        """
        self._free_list.sort(reverse=True)
        return self.stats().external_frag_ratio

    def stats(self) -> PoolStats:
        internal_waste = 0
        for b in self.blocks:
            if b.ref_count > 0 and 0 < b.valid_tokens < self.block_size:
                internal_waste += self.block_size - b.valid_tokens
        # External fragmentation: fraction of non-contiguous gaps in free block IDs.
        ext_frag = 0.0
        if len(self._free_list) > 1:
            sorted_free = sorted(self._free_list)
            runs = 1
            for i in range(1, len(sorted_free)):
                if sorted_free[i] != sorted_free[i - 1] + 1:
                    runs += 1
            ext_frag = (runs - 1) / len(sorted_free)
        return PoolStats(
            total_blocks=self.total_blocks,
            free_blocks=self.free_count,
            active_blocks=self.active_count,
            evictable_blocks=self.evictable_count,
            peak_used_blocks=self.peak_used_blocks,
            internal_waste_tokens=internal_waste,
            external_frag_ratio=ext_frag,
            evictions=self.evictions,
            full_evictions=self.full_evictions,
            swa_evictions=self.swa_evictions,
            draft_evictions=self.draft_evictions,
            allocation_failures=self.allocation_failures,
            rollbacks=self.rollbacks,
        )
