"""Memory estimation and admission control."""

from __future__ import annotations

import math

from .config import EngineConfig, KVGroupConfig, KVGroupType


class MemoryEstimator:
    """Estimates block and byte requirements for hybrid full + SWA KV-cache groups."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    def blocks_needed_for_group(
        self,
        group: KVGroupConfig,
        total_tokens: int,
        reused_blocks: int = 0,
    ) -> int:
        if total_tokens <= 0:
            return 0
        if group.group_type in (KVGroupType.SLIDING_WINDOW, KVGroupType.HIT_INERT_DRAFT):
            assert group.window_size is not None
            effective_tokens = min(total_tokens, group.window_size)
        else:
            effective_tokens = total_tokens
        needed = math.ceil(effective_tokens / self.config.block_size)
        return max(0, needed - reused_blocks)

    def estimate_request_blocks(
        self,
        prompt_len: int,
        decode_tokens: int,
        reused_by_group: dict[str, int] | None = None,
    ) -> int:
        reused_by_group = reused_by_group or {}
        total_tokens = prompt_len + max(0, decode_tokens)
        total = 0
        for grp in self.config.kv_groups:
            total += self.blocks_needed_for_group(
                grp, total_tokens, reused_blocks=reused_by_group.get(grp.group_id, 0)
            )
        return total

    def estimate_bytes(self, prompt_len: int, decode_tokens: int) -> int:
        total_tokens = prompt_len + max(0, decode_tokens)
        total = 0
        for grp in self.config.kv_groups:
            effective = (
                min(total_tokens, grp.window_size)
                if grp.window_size is not None
                else total_tokens
            )
            total += effective * grp.bytes_per_token
        return total

    def can_admit(
        self,
        prompt_len: int,
        decode_tokens: int,
        available_blocks: int,
        reused_by_group: dict[str, int] | None = None,
    ) -> bool:
        needed = self.estimate_request_blocks(prompt_len, decode_tokens, reused_by_group)
        return needed <= max(0, available_blocks - self.config.headroom_blocks)
