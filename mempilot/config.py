"""Configuration dataclasses for MemPilot-AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


NULL_BLOCK_ID = -1


class KVGroupType(str, Enum):
    FULL_ATTN = "full_attn"
    SLIDING_WINDOW = "sliding_window"
    HIT_INERT_DRAFT = "hit_inert_draft"


class PolicyMode(str, Enum):
    BASELINE = "baseline"
    FINE_GRAINED = "fine_grained"
    RETENTION_ONLY = "retention_only"
    FINE_GRAINED_RETENTION = "fine_grained_retention"
    FINE_GRAINED_ADAPTIVE = "fine_grained_adaptive"


@dataclass(frozen=True)
class KVGroupConfig:
    group_id: str
    group_type: KVGroupType
    window_size: int | None = None
    bytes_per_token: int = 128

    def __post_init__(self) -> None:
        if self.group_type in (KVGroupType.SLIDING_WINDOW, KVGroupType.HIT_INERT_DRAFT):
            if self.window_size is None or self.window_size <= 0:
                raise ValueError(f"Group {self.group_id} requires positive window_size.")
        if self.bytes_per_token <= 0:
            raise ValueError("bytes_per_token must be positive.")


@dataclass(frozen=True)
class EngineConfig:
    total_blocks: int = 256
    block_size: int = 16
    prefix_match_unit: int = 4
    policy_mode: PolicyMode = PolicyMode.FINE_GRAINED
    max_batch_tokens: int = 128
    max_active_requests: int = 8
    max_retries: int = 3
    aging_ticks: int = 10
    headroom_blocks: int = 2
    enable_retention_policy: bool = False
    kv_groups: tuple[KVGroupConfig, ...] = field(
        default_factory=lambda: (
            KVGroupConfig("full_0", KVGroupType.FULL_ATTN, window_size=None, bytes_per_token=128),
            KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=32, bytes_per_token=64),
        )
    )

    def __post_init__(self) -> None:
        if self.total_blocks <= 0:
            raise ValueError("total_blocks must be positive.")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive.")
        if self.prefix_match_unit <= 0 or self.prefix_match_unit > self.block_size:
            raise ValueError("prefix_match_unit must be in [1, block_size].")
        if self.block_size % self.prefix_match_unit != 0:
            raise ValueError("block_size must be divisible by prefix_match_unit.")
        if not self.kv_groups:
            raise ValueError("At least one KV group is required.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if self.headroom_blocks < 0:
            raise ValueError("headroom_blocks must be non-negative.")
