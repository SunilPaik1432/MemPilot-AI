"""Deterministic CPU event-driven simulator for KV-cache policies."""

from __future__ import annotations

import math
import time
from typing import Optional

from .allocator import BlockAllocator, OutOfMemoryError
from .backend import BackendError, BackendRequest, BackendResponse, InferenceBackend, ResilientBackendExecutor
from .config import NULL_BLOCK_ID, EngineConfig, PolicyMode
from .estimator import MemoryEstimator
from .eviction import AdaptiveRetentionEviction, GroupRetentionEviction, UniformLRUEviction
from .models import RequestSpec, RequestState, RequestStatus, SimulationMetrics, SimulationResult
from .oracle import CorrectnessOracle
from .prefix_cache import PrefixCacheCoordinator
from .scheduler import FairScheduler


def _percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return float(ordered[idx])


class KVSimulator:
    """Runs a seeded, deterministic workload under a configured EngineConfig."""

    def __init__(
        self,
        config: EngineConfig,
        backend: Optional[InferenceBackend] = None,
        backend_executor: Optional[ResilientBackendExecutor] = None,
    ) -> None:
        self.config = config
        if config.policy_mode in (PolicyMode.FINE_GRAINED_ADAPTIVE, PolicyMode.RETENTION_ONLY):
            eviction = AdaptiveRetentionEviction()
        elif config.enable_retention_policy or config.policy_mode == PolicyMode.FINE_GRAINED_RETENTION:
            eviction = GroupRetentionEviction()
        else:
            eviction = UniformLRUEviction()
        self.allocator = BlockAllocator(
            total_blocks=config.total_blocks,
            block_size=config.block_size,
            eviction_policy=eviction,
        )
        self.estimator = MemoryEstimator(config)
        self.cache = PrefixCacheCoordinator(config, self.allocator)
        self.scheduler = FairScheduler(config, self.estimator)
        self.oracle = CorrectnessOracle(config)
        if backend_executor is not None:
            self.backend_executor: Optional[ResilientBackendExecutor] = backend_executor
        elif backend is not None:
            self.backend_executor = ResilientBackendExecutor(
                primary=backend, max_retries=config.max_retries
            )
        else:
            self.backend_executor = None
        self.backend_responses: list[BackendResponse] = []

    def _release_request(self, req: RequestState) -> None:
        for bids in req.block_tables.values():
            self.allocator.release_many(bids)
        req.block_tables.clear()

    def _try_admit(self, req: RequestState, tick: int) -> bool:
        tokens = req.spec.prompt_tokens
        hit_tokens, hit_map, is_partial = self.cache.find_coordinated_hit(tokens)

        # Independently verify every hit before allocating or reading.
        for grp_id, hit_res in hit_map.items():
            if not self.oracle.verify_hit(
                self.allocator, grp_id, tokens, hit_res.hit_tokens, hit_res.block_ids
            ):
                hit_tokens = 0
                is_partial = False
                hit_map = {}
                break

        tx = self.allocator.begin_tx()
        new_tables: dict[str, list[int]] = {}
        try:
            total_blocks_needed = math.ceil(len(tokens) / self.config.block_size)
            for grp in self.config.kv_groups:
                hit_res = hit_map.get(grp.group_id)
                reused_ids = list(hit_res.block_ids) if hit_res else []
                for bid in reused_ids:
                    self.allocator.retain_block(bid, tx=tx)

                # Fill missing tail blocks (and drop/null out beyond SWA window).
                table: list[int] = list(reused_ids)
                for b_idx in range(len(reused_ids), total_blocks_needed):
                    bid = self.allocator.alloc_block(grp.group_id, grp.group_type, tx=tx)
                    start = b_idx * self.config.block_size
                    end = min(len(tokens), start + self.config.block_size)
                    blk = self.allocator.blocks[bid]
                    blk.token_hashes = tokens[start:end]
                    blk.valid_tokens = end - start
                    table.append(bid)
                new_tables[grp.group_id] = table

            self.allocator.commit_tx(tx)
        except OutOfMemoryError:
            self.allocator.rollback_tx(tx)
            req.retries += 1
            if req.retries > self.config.max_retries:
                req.status = RequestStatus.FAILED
                req.finished_tick = tick
            return False

        req.block_tables = new_tables
        req.admitted_tick = tick
        req.status = RequestStatus.ACTIVE
        req.prefix_hit_tokens = hit_tokens
        req.partial_hit_tokens = hit_tokens if is_partial else 0
        req.prefill_tokens_computed = len(tokens) - hit_tokens
        req.matched_group_hits = {gid: r.hit_tokens for gid, r in hit_map.items()}

        # Register computed prompt prefix into the cache for subsequent requests.
        self.cache.register_request_prefix(tokens, new_tables, tick)
        return True

    def run(
        self,
        specs: list[RequestSpec],
        workload_name: str = "custom",
        max_ticks: int = 5000,
    ) -> SimulationResult:
        t0 = time.perf_counter()
        pending = sorted((RequestState(spec=s) for s in specs), key=lambda r: (r.spec.arrival_tick, r.spec.request_id))
        waiting: list[RequestState] = []
        active: list[RequestState] = []
        finished: list[RequestState] = []
        events: list[str] = []
        ext_frag_samples: list[float] = []
        int_waste_tokens_total = 0
        prompt_tokens_total = sum(len(s.prompt_tokens) for s in specs)

        for tick in range(max_ticks):
            self.allocator.tick = tick
            # Admit newly arrived requests.
            still_pending: list[RequestState] = []
            for req in pending:
                if req.spec.arrival_tick <= tick:
                    waiting.append(req)
                else:
                    still_pending.append(req)
            pending = still_pending

            # Advance active requests & handle cancellations.
            still_active: list[RequestState] = []
            for req in active:
                if req.spec.cancel_at_step is not None and req.decode_progress >= req.spec.cancel_at_step:
                    self._release_request(req)
                    req.status = RequestStatus.CANCELLED
                    req.finished_tick = tick
                    finished.append(req)
                    events.append(f"t={tick} cancel {req.spec.request_id}")
                    continue

                req.decode_progress += 1
                if req.decode_progress >= req.spec.decode_tokens:
                    if self.backend_executor is not None:
                        breq = BackendRequest(
                            request_id=req.spec.request_id,
                            prompt=" ".join(str(t) for t in req.spec.prompt_tokens),
                            max_tokens=req.spec.decode_tokens,
                            prefix_hit_tokens=req.prefix_hit_tokens,
                            prefill_tokens_computed=req.prefill_tokens_computed,
                        )
                        try:
                            bresp = self.backend_executor.execute(breq)
                            self.backend_responses.append(bresp)
                        except BackendError as exc:
                            self._release_request(req)
                            req.status = RequestStatus.FAILED
                            req.finished_tick = tick
                            finished.append(req)
                            events.append(f"t={tick} backend_fail {req.spec.request_id}: {exc}")
                            continue
                    for bids in req.block_tables.values():
                        for bid in bids:
                            if bid != NULL_BLOCK_ID:
                                blk = self.allocator.blocks[bid]
                                if 0 < blk.valid_tokens < self.config.block_size:
                                    int_waste_tokens_total += self.config.block_size - blk.valid_tokens
                    self._release_request(req)
                    req.status = RequestStatus.COMPLETED
                    req.finished_tick = tick
                    finished.append(req)
                else:
                    still_active.append(req)
            active = still_active

            # Schedule waiting requests.
            batch = self.scheduler.pick_next_batch(
                waiting, active, self.allocator.reclaimable_count, tick
            )
            for req in batch:
                waiting.remove(req)
                if self._try_admit(req, tick):
                    active.append(req)
                elif req.status == RequestStatus.FAILED:
                    finished.append(req)
                    events.append(f"t={tick} fail {req.spec.request_id}")
                else:
                    waiting.append(req)

            if active or waiting:
                ext_frag_samples.append(self.allocator.stats().external_frag_ratio)

            if not pending and not waiting and not active:
                break

        # Final invariant & leak check.
        self.allocator.assert_invariants()
        leaked = self.allocator.active_count
        stats = self.allocator.stats()
        wall_ms = (time.perf_counter() - t0) * 1000.0

        latencies = [
            (r.finished_tick - r.spec.arrival_tick)
            for r in finished
            if r.status == RequestStatus.COMPLETED and r.finished_tick is not None
        ]
        waits = [
            (r.admitted_tick - r.spec.arrival_tick)
            for r in finished
            if r.admitted_tick is not None
        ]
        completed = [r for r in finished if r.status == RequestStatus.COMPLETED]
        cancelled = [r for r in finished if r.status == RequestStatus.CANCELLED]
        failed = [r for r in finished if r.status == RequestStatus.FAILED]

        computed_prefill = sum(r.prefill_tokens_computed for r in finished)
        hit_tokens = sum(r.prefix_hit_tokens for r in finished)
        partial_hits = sum(r.partial_hit_tokens for r in finished)
        total_decode = sum(r.decode_progress for r in completed)
        makespan = max((r.finished_tick or 0) for r in finished) + 1 if finished else 1
        int_frag_pct = (
            round(100.0 * int_waste_tokens_total / max(1, prompt_tokens_total), 2)
            if prompt_tokens_total
            else 0.0
        )
        ext_frag_pct = (
            round(100.0 * (sum(ext_frag_samples) / len(ext_frag_samples)), 2)
            if ext_frag_samples
            else 0.0
        )

        metrics = SimulationMetrics(
            policy_mode=self.config.policy_mode.value,
            workload_name=workload_name,
            total_requests=len(specs),
            completed_requests=len(completed),
            cancelled_requests=len(cancelled),
            failed_requests=len(failed),
            total_prompt_tokens=prompt_tokens_total,
            total_computed_prefill_tokens=computed_prefill,
            total_hit_tokens=hit_tokens,
            partial_hit_tokens=partial_hits,
            stale_hits_rejected=self.cache.total_stale_rejected,
            oracle_violations=len(self.oracle.violations),
            leaked_blocks=leaked,
            peak_used_blocks=stats.peak_used_blocks,
            total_blocks=stats.total_blocks,
            internal_fragmentation_pct=int_frag_pct,
            external_fragmentation_pct=ext_frag_pct,
            evictions=stats.evictions,
            full_evictions=stats.full_evictions,
            swa_evictions=stats.swa_evictions,
            draft_evictions=stats.draft_evictions,
            allocation_failures=stats.allocation_failures,
            rollbacks=stats.rollbacks,
            p50_latency_ticks=_percentile(latencies, 50),
            p95_latency_ticks=_percentile(latencies, 95),
            max_wait_ticks=max(waits) if waits else 0,
            throughput_tokens_per_tick=round((computed_prefill + total_decode) / makespan, 2),
            wall_time_ms=round(wall_ms, 2),
        )
        return SimulationResult(metrics=metrics, requests=finished, events=events)
