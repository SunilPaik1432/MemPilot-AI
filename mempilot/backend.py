"""Pluggable inference backend interface with Mock, Ollama, and OpenAI-compatible adapters."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol


class BackendError(RuntimeError):
    """Raised when an inference backend fails."""

    def __init__(self, message: str, *, retryable: bool = True, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass(frozen=True)
class BackendHealth:
    backend_name: str
    reachable: bool
    models: tuple[str, ...] = ()
    latency_ms: float = 0.0
    detail: str = ""


@dataclass(frozen=True)
class BackendRequest:
    request_id: str
    prompt: str
    max_tokens: int = 32
    prefix_hit_tokens: int = 0
    prefill_tokens_computed: int = 0
    model: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendResponse:
    request_id: str
    backend_name: str
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cached_tokens: int = 0
    prompt_eval_duration_ms: float = 0.0
    eval_duration_ms: float = 0.0
    load_duration_ms: float = 0.0
    tokens_per_sec: float = 0.0


class InferenceBackend(Protocol):
    """Minimal protocol for pluggable inference backends."""

    name: str

    def healthcheck(self) -> BackendHealth: ...

    def list_models(self) -> list[str]: ...

    def generate(self, request: BackendRequest) -> BackendResponse: ...


class MockBackend:
    """Deterministic offline backend that simulates prefill savings from KV-cache hits."""

    def __init__(
        self,
        model: str = "mock-mistral-swa",
        ms_per_prefill_token: float = 0.05,
        ms_per_decode_token: float = 0.10,
        fail_until_attempt: Optional[dict[str, int]] = None,
        permanent_failures: Optional[set[str]] = None,
    ) -> None:
        self.name = "mock"
        self.model = model
        self.ms_per_prefill_token = ms_per_prefill_token
        self.ms_per_decode_token = ms_per_decode_token
        self.fail_until_attempt = fail_until_attempt or {}
        self.permanent_failures = permanent_failures or set()
        self._attempts: dict[str, int] = {}
        self.calls: list[BackendRequest] = []

    def healthcheck(self) -> BackendHealth:
        return BackendHealth(backend_name=self.name, reachable=True, models=(self.model,), latency_ms=0.1, detail="ok")

    def list_models(self) -> list[str]:
        return [self.model]

    def generate(self, request: BackendRequest) -> BackendResponse:
        self.calls.append(request)
        attempt = self._attempts.get(request.request_id, 0) + 1
        self._attempts[request.request_id] = attempt

        if request.request_id in self.permanent_failures:
            raise BackendError(f"Permanent backend failure for {request.request_id}", retryable=False, status_code=400)

        min_ok = self.fail_until_attempt.get(request.request_id, 0)
        if attempt <= min_ok:
            raise BackendError(
                f"Transient backend timeout for {request.request_id} (attempt {attempt})",
                retryable=True,
                status_code=503,
            )

        prefill_ms = request.prefill_tokens_computed * self.ms_per_prefill_token
        decode_ms = request.max_tokens * self.ms_per_decode_token
        total_ms = round(prefill_ms + decode_ms, 3)
        return BackendResponse(
            request_id=request.request_id,
            backend_name=self.name,
            model=request.model or self.model,
            text=f"[mock:{request.request_id}:hit={request.prefix_hit_tokens}]",
            prompt_tokens=request.prefix_hit_tokens + request.prefill_tokens_computed,
            completion_tokens=request.max_tokens,
            latency_ms=total_ms,
            cached_tokens=request.prefix_hit_tokens,
        )


def _http_json(
    url: str,
    payload: Optional[dict[str, Any]] = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        retryable = exc.code >= 500 or exc.code == 429
        raise BackendError(f"HTTP {exc.code} from {url}: {exc.reason}", retryable=retryable, status_code=exc.code) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BackendError(f"Connection error to {url}: {exc}", retryable=True) from exc
    except json.JSONDecodeError as exc:
        raise BackendError(f"Invalid JSON from {url}: {exc}", retryable=False) from exc


class OllamaBackend:
    """Real local Ollama HTTP backend (/api/tags, /api/generate) using stdlib urllib."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:0.5b",
        timeout_s: float = 30.0,
    ) -> None:
        self.name = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def list_models(self) -> list[str]:
        data = _http_json(f"{self.base_url}/api/tags", timeout_s=min(self.timeout_s, 5.0))
        return [m["name"] for m in data.get("models", []) if "name" in m]

    def healthcheck(self) -> BackendHealth:
        t0 = time.perf_counter()
        try:
            models = self.list_models()
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return BackendHealth(backend_name=self.name, reachable=True, models=tuple(models), latency_ms=ms, detail="ok")
        except BackendError as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return BackendHealth(backend_name=self.name, reachable=False, latency_ms=ms, detail=str(exc))

    def generate(self, request: BackendRequest) -> BackendResponse:
        model = request.model or self.model
        t0 = time.perf_counter()
        data = _http_json(
            f"{self.base_url}/api/generate",
            payload={
                "model": model,
                "prompt": request.prompt,
                "stream": False,
                "keep_alive": "5m",
                "options": {"num_predict": request.max_tokens, "temperature": 0.0},
            },
            timeout_s=self.timeout_s,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        eval_count = int(data.get("eval_count", request.max_tokens))
        prompt_eval_ms = round(float(data.get("prompt_eval_duration", 0)) / 1e6, 2)
        eval_ms = round(float(data.get("eval_duration", 0)) / 1e6, 2)
        load_ms = round(float(data.get("load_duration", 0)) / 1e6, 2)
        tps = round(eval_count / (eval_ms / 1000.0), 2) if eval_ms > 0 else 0.0
        return BackendResponse(
            request_id=request.request_id,
            backend_name=self.name,
            model=model,
            text=data.get("response", ""),
            prompt_tokens=int(data.get("prompt_eval_count", request.prefix_hit_tokens + request.prefill_tokens_computed)),
            completion_tokens=eval_count,
            latency_ms=ms,
            cached_tokens=request.prefix_hit_tokens,
            prompt_eval_duration_ms=prompt_eval_ms,
            eval_duration_ms=eval_ms,
            load_duration_ms=load_ms,
            tokens_per_sec=tps,
        )


class OpenAICompatibleBackend:
    """Local OpenAI-compatible HTTP backend (vLLM / llama.cpp server /v1/completions)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        model: str = "default",
        timeout_s: float = 30.0,
    ) -> None:
        self.name = "openai_compatible"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def list_models(self) -> list[str]:
        data = _http_json(f"{self.base_url}/v1/models", timeout_s=min(self.timeout_s, 5.0))
        return [m["id"] for m in data.get("data", []) if "id" in m]

    def healthcheck(self) -> BackendHealth:
        t0 = time.perf_counter()
        try:
            models = self.list_models()
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return BackendHealth(backend_name=self.name, reachable=True, models=tuple(models), latency_ms=ms, detail="ok")
        except BackendError as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return BackendHealth(backend_name=self.name, reachable=False, latency_ms=ms, detail=str(exc))

    def generate(self, request: BackendRequest) -> BackendResponse:
        model = request.model or self.model
        t0 = time.perf_counter()
        data = _http_json(
            f"{self.base_url}/v1/completions",
            payload={
                "model": model,
                "prompt": request.prompt,
                "max_tokens": request.max_tokens,
                "temperature": 0.0,
            },
            timeout_s=self.timeout_s,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        choices = data.get("choices") or [{}]
        usage = data.get("usage") or {}
        return BackendResponse(
            request_id=request.request_id,
            backend_name=self.name,
            model=model,
            text=choices[0].get("text", ""),
            prompt_tokens=int(usage.get("prompt_tokens", request.prefix_hit_tokens + request.prefill_tokens_computed)),
            completion_tokens=int(usage.get("completion_tokens", request.max_tokens)),
            latency_ms=ms,
            cached_tokens=request.prefix_hit_tokens,
        )


@dataclass
class RecoveryStats:
    total_calls: int = 0
    successes: int = 0
    retries: int = 0
    failures: int = 0
    fallbacks: int = 0
    circuit_opens: int = 0


class ResilientBackendExecutor:
    """Executes backend requests with bounded retries, backoff, and optional fallback."""

    def __init__(
        self,
        primary: InferenceBackend,
        fallback: Optional[InferenceBackend] = None,
        max_retries: int = 2,
        backoff_base_s: float = 0.0,
        circuit_failure_threshold: int = 5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.circuit_failure_threshold = circuit_failure_threshold
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self.circuit_open = False
        self.stats = RecoveryStats()

    def execute(self, request: BackendRequest) -> BackendResponse:
        with self._lock:
            self.stats.total_calls += 1
            if self.circuit_open:
                if self.fallback is not None:
                    self.stats.fallbacks += 1
                    res = self.fallback.generate(request)
                    self.stats.successes += 1
                    return res
                self.stats.failures += 1
                raise BackendError("Circuit breaker is open and no fallback is configured.", retryable=False)

        last_exc: Optional[BackendError] = None
        for attempt in range(self.max_retries + 1):
            try:
                res = self.primary.generate(request)
                with self._lock:
                    self._consecutive_failures = 0
                    self.stats.successes += 1
                return res
            except BackendError as exc:
                last_exc = exc
                if not exc.retryable or attempt >= self.max_retries:
                    break
                with self._lock:
                    self.stats.retries += 1
                if self.backoff_base_s > 0.0:
                    self._sleep_fn(self.backoff_base_s * (2**attempt))

        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.circuit_failure_threshold:
                self.circuit_open = True
                self.stats.circuit_opens += 1

            if self.fallback is not None:
                self.stats.fallbacks += 1
                res = self.fallback.generate(request)
                self.stats.successes += 1
                return res

            self.stats.failures += 1
        assert last_exc is not None
        raise last_exc


def create_backend(
    kind: str,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout_s: float = 30.0,
) -> InferenceBackend:
    """Factory for supported inference backends."""
    norm = kind.strip().lower()
    if norm == "mock":
        return MockBackend(model=model or "mock-mistral-swa")
    if norm == "ollama":
        return OllamaBackend(
            base_url=base_url or "http://127.0.0.1:11434",
            model=model or "qwen2.5:0.5b",
            timeout_s=timeout_s,
        )
    if norm in ("openai", "openai_compatible", "vllm", "llamacpp"):
        return OpenAICompatibleBackend(
            base_url=base_url or "http://127.0.0.1:8000",
            model=model or "default",
            timeout_s=timeout_s,
        )
    raise ValueError(f"Unsupported backend kind: {kind}")
