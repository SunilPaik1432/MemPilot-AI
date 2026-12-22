"""Data models for requests, blocks, prefix entries, and simulation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .config import KVGroupType


class RequestStatus(str, Enum):
    QUEUED = "queued"
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    group_id: Optional[str] = None
    group_type: Optional[KVGroupType] = None
    token_hashes: Optional[tuple[int, ...]] = None
    prefix_key: Optional[str] = None
    is_partial: bool = False
    valid_tokens: int = 0
    last_access_tick: int = 0
    hit_count: int = 0
    eviction_epoch: int = 0

    @property
    def is_free(self) -> bool:
        return self.ref_count == 0 and self.prefix_key is None and self.group_id is None

    @property
    def is_evictable(self) -> bool:
        return self.ref_count == 0 and self.prefix_key is not None


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    prompt_tokens: tuple[int, ...]
    decode_tokens: int = 4
    arrival_tick: int = 0
    cancel_at_step: Optional[int] = None
    priority: int = 1
    tenant: str = "default"


@dataclass
class RequestState:
    spec: RequestSpec
    status: RequestStatus = RequestStatus.QUEUED
    admitted_tick: Optional[int] = None
    finished_tick: Optional[int] = None
    prefill_tokens_computed: int = 0
    prefix_hit_tokens: int = 0
    partial_hit_tokens: int = 0
    decode_progress: int = 0
    retries: int = 0
    block_tables: dict[str, list[int]] = field(default_factory=dict)
    matched_group_hits: dict[str, int] = field(default_factory=dict)


@dataclass
class PrefixHitResult:
    group_id: str
    hit_tokens: int
    block_ids: list[int]
    is_partial: bool = False
    rejected_stale: bool = False


@dataclass
class PoolStats:
    total_blocks: int
    free_blocks: int
    active_blocks: int
    evictable_blocks: int
    peak_used_blocks: int
    internal_waste_tokens: int
    external_frag_ratio: float
    evictions: int
    full_evictions: int
    swa_evictions: int
    draft_evictions: int
    allocation_failures: int
    rollbacks: int


@dataclass
class SimulationMetrics:
    policy_mode: str
    workload_name: str
    total_requests: int
    completed_requests: int
    cancelled_requests: int
    failed_requests: int
    total_prompt_tokens: int
    total_computed_prefill_tokens: int
    total_hit_tokens: int
    partial_hit_tokens: int
    stale_hits_rejected: int
    oracle_violations: int
    leaked_blocks: int
    peak_used_blocks: int
    total_blocks: int
    internal_fragmentation_pct: float
    external_fragmentation_pct: float
    evictions: int
    full_evictions: int
    swa_evictions: int
    draft_evictions: int
    allocation_failures: int
    rollbacks: int
    p50_latency_ticks: float
    p95_latency_ticks: float
    max_wait_ticks: int
    throughput_tokens_per_tick: float
    wall_time_ms: float

    @property
    def prefix_hit_rate_pct(self) -> float:
        if self.total_prompt_tokens == 0:
            return 0.0
        return round(100.0 * self.total_hit_tokens / self.total_prompt_tokens, 2)


@dataclass
class SimulationResult:
    metrics: SimulationMetrics
    requests: list[RequestState]
    events: list[str] = field(default_factory=list)
