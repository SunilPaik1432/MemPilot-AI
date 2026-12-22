"""Independent correctness oracle verifying KV-cache hit validity."""

from __future__ import annotations

from .allocator import BlockAllocator
from .config import NULL_BLOCK_ID, EngineConfig, KVGroupConfig


class CorrectnessOracle:
    """Independently validates every reused KV block against exact token slices.

    Does not trust prefix-cache hash tables: inspects live physical blocks directly
    to catch stale reads, missing interior window blocks, wrong group ownership, or
    misaligned NULL padding.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.group_map: dict[str, KVGroupConfig] = {g.group_id: g for g in config.kv_groups}
        self.violations: list[str] = []

    def verify_hit(
        self,
        allocator: BlockAllocator,
        group_id: str,
        prompt_tokens: tuple[int, ...],
        hit_tokens: int,
        block_ids: list[int],
    ) -> bool:
        if hit_tokens == 0:
            return True
        grp = self.group_map.get(group_id)
        if grp is None:
            self.violations.append(f"Unknown group_id: {group_id}")
            return False

        win_start = max(0, hit_tokens - grp.window_size) if grp.window_size is not None else 0
        first_needed = win_start // self.config.block_size
        last_exclusive = (hit_tokens + self.config.block_size - 1) // self.config.block_size

        if len(block_ids) < last_exclusive:
            self.violations.append(
                f"{group_id}: block_ids too short ({len(block_ids)} < {last_exclusive}) for hit={hit_tokens}"
            )
            return False

        for b_idx in range(last_exclusive):
            bid = block_ids[b_idx]
            if b_idx < first_needed:
                if bid != NULL_BLOCK_ID:
                    self.violations.append(
                        f"{group_id}: expected NULL_BLOCK_ID before window start at idx={b_idx}, got {bid}"
                    )
                    return False
                continue
            if bid == NULL_BLOCK_ID or bid < 0 or bid >= allocator.total_blocks:
                self.violations.append(
                    f"{group_id}: missing/invalid physical block inside active window at idx={b_idx}: {bid}"
                )
                return False
            blk = allocator.blocks[bid]
            if blk.is_free:
                self.violations.append(f"{group_id}: hit references free block {bid} at idx={b_idx}")
                return False
            if blk.group_id != group_id:
                self.violations.append(
                    f"{group_id}: cross-group block leak {bid} owned by {blk.group_id}"
                )
                return False
            start = b_idx * self.config.block_size
            end = min(hit_tokens, start + self.config.block_size)
            expected = prompt_tokens[start:end]
            if blk.token_hashes is None or blk.token_hashes[: len(expected)] != expected:
                self.violations.append(
                    f"{group_id}: token mismatch in block {bid} at [{start}:{end}]"
                )
                return False
        return True
