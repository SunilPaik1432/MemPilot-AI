"""Targeted tests for pluggable backends, recovery, CoW cloning, and DRR scheduling."""

from __future__ import annotations

import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mempilot.allocator import BlockAllocator
from mempilot.backend import (
    BackendError,
    BackendRequest,
    MockBackend,
    OllamaBackend,
    OpenAICompatibleBackend,
    ResilientBackendExecutor,
)
from mempilot.benchmarks import make_hybrid_draft_pressure_workload, make_unaligned_shared_prefix_workload
from mempilot.config import EngineConfig, KVGroupConfig, KVGroupType, PolicyMode
from mempilot.models import RequestSpec, RequestStatus
from mempilot.simulator import KVSimulator


class _StubHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/tags":
            body = json.dumps({"models": [{"name": "qwen2.5:0.5b"}]}).encode("utf-8")
        elif self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "mistral-7b-local"}]}).encode("utf-8")
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.path == "/api/generate":
            body = json.dumps({"response": "ok-ollama", "prompt_eval_count": 12, "eval_count": 4}).encode("utf-8")
        elif self.path == "/v1/completions":
            body = json.dumps(
                {"choices": [{"text": "ok-openai"}], "usage": {"prompt_tokens": 10, "completion_tokens": 3}}
            ).encode("utf-8")
        else:
            self.send_response(503)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class BackendAndRecoveryTests(unittest.TestCase):
    def test_simulator_with_mock_backend_shows_prefix_latency_savings(self) -> None:
        specs = make_unaligned_shared_prefix_workload(seed=42, count=16)

        base_backend = MockBackend()
        base_sim = KVSimulator(EngineConfig(total_blocks=192, policy_mode=PolicyMode.BASELINE), backend=base_backend)
        base_res = base_sim.run(specs, workload_name="backend_baseline")

        fg_backend = MockBackend()
        fg_sim = KVSimulator(EngineConfig(total_blocks=192, policy_mode=PolicyMode.FINE_GRAINED), backend=fg_backend)
        fg_res = fg_sim.run(specs, workload_name="backend_fine_grained")

        self.assertEqual(base_res.metrics.leaked_blocks, 0)
        self.assertEqual(fg_res.metrics.leaked_blocks, 0)
        self.assertEqual(fg_res.metrics.oracle_violations, 0)
        self.assertEqual(len(fg_sim.backend_responses), len(specs))

        base_avg_ms = sum(r.latency_ms for r in base_sim.backend_responses) / len(base_sim.backend_responses)
        fg_avg_ms = sum(r.latency_ms for r in fg_sim.backend_responses) / len(fg_sim.backend_responses)
        self.assertLess(fg_avg_ms, base_avg_ms)

    def test_transient_backend_error_recovers_with_bounded_retries(self) -> None:
        specs = [
            RequestSpec("req-0", tuple(f"t{i}" for i in range(16)), decode_tokens=2, arrival_tick=0),
            RequestSpec("req-1", tuple(f"t{i}" for i in range(16)), decode_tokens=2, arrival_tick=1),
        ]
        backend = MockBackend(fail_until_attempt={"req-0": 2})
        sim = KVSimulator(EngineConfig(total_blocks=64, max_retries=2), backend=backend)
        res = sim.run(specs, workload_name="transient_recovery")

        self.assertEqual(res.metrics.completed_requests, 2)
        self.assertEqual(res.metrics.failed_requests, 0)
        self.assertEqual(res.metrics.leaked_blocks, 0)
        self.assertIsNotNone(sim.backend_executor)
        assert sim.backend_executor is not None
        self.assertEqual(sim.backend_executor.stats.retries, 2)

    def test_permanent_backend_failure_releases_blocks_without_leak(self) -> None:
        specs = [
            RequestSpec("bad-req", tuple(f"t{i}" for i in range(20)), decode_tokens=2, arrival_tick=0),
            RequestSpec("good-req", tuple(f"t{i}" for i in range(20)), decode_tokens=2, arrival_tick=1),
        ]
        backend = MockBackend(permanent_failures={"bad-req"})
        sim = KVSimulator(EngineConfig(total_blocks=64, max_retries=2), backend=backend)
        res = sim.run(specs, workload_name="permanent_failure_cleanup")

        self.assertEqual(res.metrics.failed_requests, 1)
        self.assertEqual(res.metrics.completed_requests, 1)
        self.assertEqual(res.metrics.leaked_blocks, 0)
        self.assertEqual(res.metrics.oracle_violations, 0)
        sim.allocator.assert_invariants()

    def test_circuit_breaker_opens_and_routes_to_fallback(self) -> None:
        primary = MockBackend(permanent_failures={"r1", "r2", "r3"})
        fallback = MockBackend(model="fallback-local")
        executor = ResilientBackendExecutor(
            primary=primary,
            fallback=fallback,
            max_retries=0,
            circuit_failure_threshold=2,
        )
        # First 2 calls fail on primary, open circuit, and fall back.
        r1 = executor.execute(BackendRequest(request_id="r1", prompt="hi", max_tokens=4))
        r2 = executor.execute(BackendRequest(request_id="r2", prompt="hi", max_tokens=4))
        # Third call bypasses primary directly via open circuit.
        r3 = executor.execute(BackendRequest(request_id="r3", prompt="hi", max_tokens=4))

        self.assertTrue(executor.circuit_open)
        self.assertEqual(executor.stats.circuit_opens, 1)
        self.assertEqual(executor.stats.fallbacks, 3)
        self.assertEqual(len(primary.calls), 2)
        self.assertEqual([r1.model, r2.model, r3.model], ["fallback-local"] * 3)

    def test_http_backends_against_local_stub_server(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHTTPHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            ollama = OllamaBackend(base_url=url, model="qwen2.5:0.5b", timeout_s=5.0)
            oh = ollama.healthcheck()
            self.assertTrue(oh.reachable)
            self.assertEqual(oh.models, ("qwen2.5:0.5b",))
            oresp = ollama.generate(BackendRequest(request_id="o1", prompt="hello", max_tokens=4))
            self.assertEqual(oresp.text, "ok-ollama")
            self.assertEqual(oresp.prompt_tokens, 12)

            oai = OpenAICompatibleBackend(base_url=url, model="mistral-7b-local", timeout_s=5.0)
            ah = oai.healthcheck()
            self.assertTrue(ah.reachable)
            self.assertEqual(ah.models, ("mistral-7b-local",))
            aresp = oai.generate(BackendRequest(request_id="a1", prompt="hello", max_tokens=3))
            self.assertEqual(aresp.text, "ok-openai")
            self.assertEqual(aresp.completion_tokens, 3)

            # Unreachable port returns reachable=False cleanly.
            dead = OllamaBackend(base_url="http://127.0.0.1:1", timeout_s=0.5)
            self.assertFalse(dead.healthcheck().reachable)
            with self.assertRaises(BackendError):
                dead.generate(BackendRequest(request_id="x", prompt="hi", max_tokens=1))
        finally:
            server.shutdown()
            server.server_close()

    def test_cow_clone_block_and_compaction_preserve_invariants(self) -> None:
        alloc = BlockAllocator(total_blocks=16, block_size=8)
        tx = alloc.begin_tx()
        bid = alloc.alloc_block("full_0", KVGroupType.FULL_ATTN, tx=tx)
        alloc.blocks[bid].token_hashes = ("a", "b", "c")
        alloc.blocks[bid].valid_tokens = 3
        alloc.retain_block(bid, tx=tx)
        alloc.commit_tx(tx)

        self.assertEqual(alloc.blocks[bid].ref_count, 2)
        cloned = alloc.cow_clone_block(bid)
        self.assertNotEqual(cloned, bid)
        self.assertEqual(alloc.blocks[bid].ref_count, 1)
        self.assertEqual(alloc.blocks[cloned].ref_count, 1)
        self.assertEqual(alloc.blocks[cloned].token_hashes, ("a", "b", "c"))

        # In-place when ref_count == 1
        self.assertEqual(alloc.cow_clone_block(cloned), cloned)
        alloc.release_many([bid, cloned])
        frag = alloc.compact_free_list()
        self.assertEqual(frag, 0.0)
        alloc.assert_invariants()

    def test_concurrent_resilient_executor_is_thread_safe(self) -> None:
        fail_map = {f"c-{i}": 1 for i in range(0, 16, 4)}
        backend = MockBackend(fail_until_attempt=fail_map)
        executor = ResilientBackendExecutor(primary=backend, max_retries=2)

        def _call(idx: int) -> str:
            resp = executor.execute(BackendRequest(request_id=f"c-{idx}", prompt="hi", max_tokens=2))
            return resp.request_id

        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(_call, range(16)))

        self.assertEqual(len(ids), 16)
        self.assertEqual(executor.stats.total_calls, 16)
        self.assertEqual(executor.stats.successes, 16)
        self.assertEqual(executor.stats.retries, 4)
        self.assertEqual(executor.stats.failures, 0)

    def test_cancellation_under_memory_pressure_zero_leaks(self) -> None:
        specs = [
            RequestSpec(
                f"press-{i}",
                tuple(100 + j for j in range(28)),
                decode_tokens=4,
                arrival_tick=i // 4,
                cancel_at_step=1 if i % 2 == 0 else None,
            )
            for i in range(20)
        ]
        cfg = EngineConfig(total_blocks=40, block_size=8, max_active_requests=6, max_retries=2)
        res = KVSimulator(cfg).run(specs, workload_name="cancel_pressure")
        self.assertGreater(res.metrics.cancelled_requests, 0)
        self.assertEqual(res.metrics.leaked_blocks, 0)
        self.assertEqual(res.metrics.oracle_violations, 0)

    def test_drr_and_aging_prevent_low_priority_tenant_starvation(self) -> None:
        specs = [RequestSpec("low-0", tuple(range(16)), decode_tokens=2, arrival_tick=0, priority=0, tenant="free")]
        for i in range(18):
            specs.append(
                RequestSpec(f"high-{i}", tuple(range(100, 116)), decode_tokens=3, arrival_tick=i // 2, priority=5, tenant="pro")
            )
        cfg = EngineConfig(total_blocks=64, max_active_requests=2, aging_ticks=2)
        res = KVSimulator(cfg).run(specs, workload_name="tenant_fairness")
        low = [r for r in res.requests if r.spec.request_id == "low-0"][0]
        self.assertEqual(low.status, RequestStatus.COMPLETED)
        self.assertLess(low.finished_tick or 9999, 40)
        self.assertEqual(res.metrics.leaked_blocks, 0)

    def test_hybrid_draft_exemption_reduces_evictions_without_losing_hits(self) -> None:
        specs = make_hybrid_draft_pressure_workload(seed=7, count=30)
        groups = (
            KVGroupConfig("full_0", KVGroupType.FULL_ATTN, window_size=None, bytes_per_token=128),
            KVGroupConfig("swa_0", KVGroupType.SLIDING_WINDOW, window_size=32, bytes_per_token=64),
            KVGroupConfig("draft_0", KVGroupType.HIT_INERT_DRAFT, window_size=16, bytes_per_token=32),
        )
        base = KVSimulator(EngineConfig(total_blocks=96, policy_mode=PolicyMode.BASELINE, kv_groups=groups)).run(specs)
        fg = KVSimulator(EngineConfig(total_blocks=96, policy_mode=PolicyMode.FINE_GRAINED, kv_groups=groups)).run(specs)
        fga = KVSimulator(EngineConfig(total_blocks=96, policy_mode=PolicyMode.FINE_GRAINED_ADAPTIVE, kv_groups=groups)).run(specs)

        self.assertLess(fga.metrics.evictions, fg.metrics.evictions)
        self.assertLess(fga.metrics.evictions, base.metrics.evictions)
        self.assertEqual(fga.metrics.draft_evictions, 0)
        self.assertGreaterEqual(fga.metrics.prefix_hit_rate_pct, fg.metrics.prefix_hit_rate_pct)
        self.assertEqual(fga.metrics.leaked_blocks, 0)
        self.assertEqual(fga.metrics.oracle_violations, 0)

    def test_oom_rollback_and_retry_exhaustion_preserves_invariants(self) -> None:
        # Pool too small for 48-token prompt across 2 groups (needs 6 blocks, pool has 4)
        specs = [RequestSpec("oom-0", tuple(range(48)), decode_tokens=2, arrival_tick=0)]
        cfg = EngineConfig(total_blocks=4, block_size=16, headroom_blocks=0, max_retries=1)
        sim = KVSimulator(cfg)
        res = sim.run(specs, workload_name="oom_exhaustion")
        self.assertEqual(res.metrics.leaked_blocks, 0)
        sim.allocator.assert_invariants()


if __name__ == "__main__":
    unittest.main()
