"""Prefix cache managers: baseline block-aligned vs. fine-grained SWA (#53786)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

from .allocator import BlockAllocator
from .config import NULL_BLOCK_ID, EngineConfig, KVGroupConfig, KVGroupType, PolicyMode
from .models import Block, PrefixHitResult


def _hash_tokens(group_id: str, start_idx: int, tokens: tuple[int, ...]) -> tuple[str, int, tuple[int, ...]]:
    """Collision-free canonical prefix key (replaces per-token blake2b loop)."""
    return (group_id, start_idx, tokens)


@dataclass
class _PartialEntry:
    block_id: int
    end_tok: int
    block_start_tok: int
    expected_tokens: tuple[int, ...]
    prefix_key: Any
    window_start_tok: int


class GroupPrefixIndex:
    """Tracks cached full blocks and (optionally) partial-tail SWA endpoints for one group."""

    def __init__(
        self,
        group: KVGroupConfig,
        block_size: int,
        match_unit: int,
        fine_grained: bool,
        skip_cache_registration: bool = False,
    ) -> None:
        self.group = group
        self.block_size = block_size
        self.match_unit = match_unit
        self.fine_grained = fine_grained
        self.skip_cache_registration = skip_cache_registration
        self.full_blocks: dict[Any, int] = {}
        self.partial_tails: dict[Any, _PartialEntry] = {}
        self.stale_hits_rejected = 0

    def on_block_evicted(self, block: Block) -> None:
        if block.prefix_key is not None:
            if self.full_blocks.get(block.prefix_key) == block.block_id:
                del self.full_blocks[block.prefix_key]
            # Remove any partial entries referencing this evicted physical block.
            stale_keys = [k for k, entry in self.partial_tails.items() if entry.block_id == block.block_id]
            for k in stale_keys:
                del self.partial_tails[k]

    def _window_start(self, end_tok: int) -> int:
        if self.group.window_size is None:
            return 0
        return max(0, end_tok - self.group.window_size)

    def _is_block_valid(
        self,
        allocator: BlockAllocator,
        block_id: int,
        expected_tokens: tuple[int, ...],
        start_idx: int,
    ) -> bool:
        if block_id == NULL_BLOCK_ID or block_id < 0 or block_id >= allocator.total_blocks:
            return False
        blk = allocator.blocks[block_id]
        if blk.is_free or blk.group_id != self.group.group_id:
            return False
        if blk.token_hashes is None or len(blk.token_hashes) < len(expected_tokens):
            return False
        return blk.token_hashes[: len(expected_tokens)] == expected_tokens

    def register_blocks(
        self,
        allocator: BlockAllocator,
        tokens: tuple[int, ...],
        block_ids: list[int],
        tick: int,
        block_offset: int = 0,
    ) -> None:
        """Register full blocks and, when fine-grained, partial-tail SWA checkpoints."""
        if self.skip_cache_registration:
            return
        total_len = len(tokens)
        num_full = total_len // self.block_size
        # Register full blocks that map to live physical blocks.
        for logical_idx in range(block_offset, num_full):
            rel = logical_idx - block_offset
            if rel < 0 or rel >= len(block_ids):
                continue
            bid = block_ids[rel]
            if bid == NULL_BLOCK_ID:
                continue
            start = logical_idx * self.block_size
            end = start + self.block_size
            chunk = tokens[start:end]
            key = _hash_tokens(self.group.group_id, start, chunk)
            blk = allocator.blocks[bid]
            blk.group_id = self.group.group_id
            blk.group_type = self.group.group_type
            blk.token_hashes = chunk
            blk.prefix_key = key
            blk.is_partial = False
            blk.valid_tokens = len(chunk)
            blk.last_access_tick = tick
            self.full_blocks[key] = bid

        # Sub-block partial checkpoint registration (fine-grained #53786).
        # Register every prefix_match_unit-aligned sub-block endpoint inside live
        # physical blocks (both full blocks and trailing partial blocks) so a later
        # request diverging mid-block still gets a validated fine-grained prefix hit.
        if self.fine_grained:
            last_logical_exclusive = math.ceil(total_len / self.block_size)
            for logical_idx in range(block_offset, last_logical_exclusive):
                rel = logical_idx - block_offset
                if rel < 0 or rel >= len(block_ids):
                    continue
                bid = block_ids[rel]
                if bid == NULL_BLOCK_ID:
                    continue
                start = logical_idx * self.block_size
                block_valid_len = min(self.block_size, total_len - start)
                if block_valid_len < self.match_unit:
                    continue
                blk = allocator.blocks[bid]
                blk.group_id = self.group.group_id
                blk.group_type = self.group.group_type
                blk.token_hashes = tokens[start : start + block_valid_len]
                blk.valid_tokens = block_valid_len
                blk.last_access_tick = tick
                if blk.prefix_key is None:
                    full_aligned = (block_valid_len // self.match_unit) * self.match_unit
                    blk.prefix_key = _hash_tokens(self.group.group_id, start, tokens[start : start + full_aligned])
                    blk.is_partial = block_valid_len < self.block_size

                max_sub = (block_valid_len // self.match_unit) * self.match_unit
                for sub_len in range(self.match_unit, max_sub + 1, self.match_unit):
                    if sub_len == self.block_size:
                        continue
                    end_tok = start + sub_len
                    chunk = tokens[start:end_tok]
                    pkey = _hash_tokens(self.group.group_id, start, chunk)
                    self.partial_tails[pkey] = _PartialEntry(
                        block_id=bid,
                        end_tok=end_tok,
                        block_start_tok=start,
                        expected_tokens=chunk,
                        prefix_key=pkey,
                        window_start_tok=self._window_start(end_tok),
                    )

    def _collect_validated_window_blocks(
        self,
        allocator: BlockAllocator,
        tokens: tuple[int, ...],
        end_tok: int,
        endpoint_block_id: Optional[int] = None,
    ) -> Optional[list[int]]:
        """Validate every interior block in [window_start, end_tok) and build block run.

        Prepends NULL_BLOCK_ID for logical blocks strictly before the sliding window start
        so physical block-table indices remain aligned with logical sequence positions.
        """
        win_start = self._window_start(end_tok)
        first_needed_block = win_start // self.block_size
        last_block_exclusive = math.ceil(end_tok / self.block_size)
        run: list[int] = [NULL_BLOCK_ID] * first_needed_block

        for b_idx in range(first_needed_block, last_block_exclusive):
            start = b_idx * self.block_size
            slice_end = min(end_tok, start + self.block_size)
            expected = tokens[start:slice_end]
            is_endpoint = slice_end < start + self.block_size and endpoint_block_id is not None

            if is_endpoint:
                bid = endpoint_block_id
                assert bid is not None
                if not self._is_block_valid(allocator, bid, expected, start):
                    self.stale_hits_rejected += 1
                    return None
                run.append(bid)
            else:
                key = _hash_tokens(self.group.group_id, start, expected)
                bid = self.full_blocks.get(key)
                if bid is None or not self._is_block_valid(allocator, bid, expected, start):
                    if b_idx == last_block_exclusive - 1:
                        return None
                    # Interior block evicted or invalid while endpoint survived -> reject stale hit!
                    self.stale_hits_rejected += 1
                    return None
                run.append(bid)
        return run

    def find_longest_hit(
        self,
        allocator: BlockAllocator,
        tokens: tuple[int, ...],
    ) -> PrefixHitResult:
        total_len = len(tokens)
        if total_len < self.block_size and not (self.fine_grained and total_len >= self.match_unit):
            return PrefixHitResult(self.group.group_id, 0, [])

        # 1. Check longest full-block aligned hit first.
        max_full_blocks = total_len // self.block_size
        best_full_end = 0
        best_full_run: list[int] = []
        for b_count in range(max_full_blocks, 0, -1):
            end_tok = b_count * self.block_size
            # Quick check on the endpoint full block before validating interior window.
            ep_start = (b_count - 1) * self.block_size
            ep_key = _hash_tokens(self.group.group_id, ep_start, tokens[ep_start:end_tok])
            if ep_key not in self.full_blocks:
                continue
            run = self._collect_validated_window_blocks(allocator, tokens, end_tok)
            if run is not None:
                best_full_end = end_tok
                best_full_run = run
                break

        if not self.fine_grained:
            return PrefixHitResult(
                group_id=self.group.group_id,
                hit_tokens=best_full_end,
                block_ids=best_full_run,
                is_partial=False,
            )

        # 2. Fine-grained: check partial-tail candidates strictly beyond best_full_end.
        max_aligned = (total_len // self.match_unit) * self.match_unit
        candidate_ends = list(range(max_aligned, best_full_end, -self.match_unit))
        for end_tok in candidate_ends:
            if end_tok % self.block_size == 0:
                continue
            ep_start = (end_tok // self.block_size) * self.block_size
            chunk = tokens[ep_start:end_tok]
            pkey = _hash_tokens(self.group.group_id, ep_start, chunk)
            entry = self.partial_tails.get(pkey)
            if entry is None:
                continue
            run = self._collect_validated_window_blocks(
                allocator, tokens, end_tok, endpoint_block_id=entry.block_id
            )
            if run is not None:
                return PrefixHitResult(
                    group_id=self.group.group_id,
                    hit_tokens=end_tok,
                    block_ids=run,
                    is_partial=True,
                )

        return PrefixHitResult(
            group_id=self.group.group_id,
            hit_tokens=best_full_end,
            block_ids=best_full_run,
            is_partial=False,
        )


class PrefixCacheCoordinator:
    """Coordinates prefix lookup across hybrid full-attention and SWA KV-cache groups."""

    def __init__(self, config: EngineConfig, allocator: BlockAllocator) -> None:
        self.config = config
        self.allocator = allocator
        self.fine_grained = config.policy_mode in (
            PolicyMode.FINE_GRAINED,
            PolicyMode.FINE_GRAINED_RETENTION,
            PolicyMode.FINE_GRAINED_ADAPTIVE,
        )
        self.retention_active = config.enable_retention_policy or config.policy_mode in (
            PolicyMode.RETENTION_ONLY,
            PolicyMode.FINE_GRAINED_RETENTION,
            PolicyMode.FINE_GRAINED_ADAPTIVE,
        )
        self.groups: dict[str, GroupPrefixIndex] = {
            grp.group_id: GroupPrefixIndex(
                group=grp,
                block_size=config.block_size,
                match_unit=config.prefix_match_unit,
                fine_grained=self.fine_grained,
                skip_cache_registration=(self.retention_active and grp.group_type == KVGroupType.HIT_INERT_DRAFT),
            )
            for grp in config.kv_groups
        }
        self._prev_on_evict = allocator.on_evict
        allocator.on_evict = self._handle_eviction

    def _handle_eviction(self, block: Block) -> None:
        if block.group_id is not None and block.group_id in self.groups:
            self.groups[block.group_id].on_block_evicted(block)
        if self._prev_on_evict is not None:
            self._prev_on_evict(block)

    @property
    def total_stale_rejected(self) -> int:
        return sum(idx.stale_hits_rejected for idx in self.groups.values())

    def find_coordinated_hit(
        self, tokens: tuple[int, ...]
    ) -> tuple[int, dict[str, PrefixHitResult], bool]:
        """Return (coordinated_hit_tokens, per_group_results, is_partial).

        For HIT_INERT_DRAFT groups under retention mode (RFC #54661), their hit
        length does not artificially choke target FULL_ATTN + SWA hit reuse.
        """
        results: dict[str, PrefixHitResult] = {}
        constraining_hits: list[int] = []
        for grp in self.config.kv_groups:
            res = self.groups[grp.group_id].find_longest_hit(self.allocator, tokens)
            results[grp.group_id] = res
            if grp.group_type == KVGroupType.HIT_INERT_DRAFT and self.retention_active:
                continue
            constraining_hits.append(res.hit_tokens)

        common = min(constraining_hits) if constraining_hits else 0
        # Never consume 100% of prompt tokens as cached if we need at least 1 token to step,
        # keep common <= len(tokens) - 1 when prompt non-empty.
        if len(tokens) > 0 and common >= len(tokens):
            common = max(0, len(tokens) - self.config.prefix_match_unit)
            if not self.fine_grained:
                common = (common // self.config.block_size) * self.config.block_size

        is_partial = (common % self.config.block_size) != 0 and common > 0
        # Re-trim / revalidate each group's block run at the coordinated boundary `common`.
        # Critically, for sliding-window groups, trimming a run built for a longer hit can
        # expose NULL_BLOCK_ID padding inside the shorter window; rebuild & revalidate at `common`!
        final_common = common
        for grp_id, res in list(results.items()):
            if final_common == 0:
                results[grp_id] = PrefixHitResult(group_id=grp_id, hit_tokens=0, block_ids=[], is_partial=False)
                continue
            if res.hit_tokens == final_common:
                continue
            if res.hit_tokens > final_common:
                idx = self.groups[grp_id]
                # Rebuild validated block run specifically for endpoint `final_common`.
                ep_bid: Optional[int] = None
                if final_common % self.config.block_size != 0:
                    ep_start = (final_common // self.config.block_size) * self.config.block_size
                    pkey = _hash_tokens(grp_id, ep_start, tokens[ep_start:final_common])
                    entry = idx.partial_tails.get(pkey)
                    if entry is None:
                        final_common = 0
                        break
                    ep_bid = entry.block_id
                rebuilt = idx._collect_validated_window_blocks(
                    self.allocator, tokens, final_common, endpoint_block_id=ep_bid
                )
                if rebuilt is None:
                    final_common = 0
                    break
                results[grp_id] = PrefixHitResult(
                    group_id=grp_id,
                    hit_tokens=final_common,
                    block_ids=rebuilt,
                    is_partial=is_partial,
                )
            else:
                results[grp_id] = PrefixHitResult(
                    group_id=grp_id,
                    hit_tokens=0,
                    block_ids=[],
                    is_partial=False,
                )

        if final_common == 0:
            is_partial = False
            for grp_id in list(results.keys()):
                results[grp_id] = PrefixHitResult(group_id=grp_id, hit_tokens=0, block_ids=[], is_partial=False)
        return final_common, results, is_partial

    def register_request_prefix(
        self,
        tokens: tuple[int, ...],
        block_tables: dict[str, list[int]],
        tick: int,
    ) -> None:
        for grp_id, bids in block_tables.items():
            idx = self.groups.get(grp_id)
            if idx is None:
                continue
            idx.register_blocks(self.allocator, tokens, bids, tick, block_offset=0)
