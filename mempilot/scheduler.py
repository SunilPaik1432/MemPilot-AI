"""Budget-aware fair scheduler with adaptive batching, aging, and backpressure."""

from __future__ import annotations

from .config import EngineConfig
from .estimator import MemoryEstimator
from .models import RequestState


class FairScheduler:
    """Orders waiting requests with priority + aging to avoid starvation."""

    def __init__(self, config: EngineConfig, estimator: MemoryEstimator, quantum_tokens: int = 64) -> None:
        self.config = config
        self.estimator = estimator
        self.quantum_tokens = max(1, quantum_tokens)
        self._tenant_deficits: dict[str, int] = {}

    def _tenant_key(self, req: RequestState) -> str:
        # Group requests into fair-share classes by tenant and priority tier.
        return f"{req.spec.tenant}:{req.spec.priority}"

    def pick_next_batch(
        self,
        waiting: list[RequestState],
        active: list[RequestState],
        available_blocks: int,
        tick: int,
    ) -> list[RequestState]:
        if len(active) >= self.config.max_active_requests:
            return []

        slots = self.config.max_active_requests - len(active)
        # Budget-aware token cap scales down smoothly under memory pressure.
        pressure = 1.0 - min(1.0, available_blocks / max(1, self.config.total_blocks))
        if pressure > 0.85:
            token_budget = max(self.config.block_size, self.config.max_batch_tokens // 4)
        elif pressure > 0.65:
            token_budget = max(self.config.block_size, self.config.max_batch_tokens // 2)
        else:
            token_budget = self.config.max_batch_tokens

        # Replenish DRR deficit for waiting classes.
        seen_tenants = {self._tenant_key(req) for req in waiting}
        for tkey in seen_tenants:
            self._tenant_deficits[tkey] = min(
                self.quantum_tokens * 4,
                self._tenant_deficits.get(tkey, 0) + self.quantum_tokens,
            )

        # Sort by effective priority boosted by waiting age + DRR deficit (prevents starvation).
        def sort_key(req: RequestState) -> tuple[float, int, str]:
            wait = max(0, tick - req.spec.arrival_tick)
            age_boost = wait / max(1, self.config.aging_ticks)
            deficit_boost = self._tenant_deficits.get(self._tenant_key(req), 0) / self.quantum_tokens
            return (-(req.spec.priority + age_boost + 0.1 * deficit_boost), req.spec.arrival_tick, req.spec.request_id)

        ordered = sorted(waiting, key=sort_key)
        selected: list[RequestState] = []
        used_tokens = 0
        reserved_blocks = 0

        for req in ordered:
            if len(selected) >= slots:
                break
            req_tokens = len(req.spec.prompt_tokens)
            if selected and used_tokens + req_tokens > token_budget:
                continue
            rem_blocks = max(0, available_blocks - reserved_blocks)
            if not self.estimator.can_admit(req_tokens, req.spec.decode_tokens, rem_blocks):
                # Backpressure: skip request that cannot fit right now.
                continue
            est = self.estimator.estimate_request_blocks(req_tokens, req.spec.decode_tokens)
            reserved_blocks += est
            used_tokens += req_tokens
            tkey = self._tenant_key(req)
            self._tenant_deficits[tkey] = max(0, self._tenant_deficits.get(tkey, 0) - req_tokens)
            selected.append(req)
        return selected
