"""Two clients against the same misbehaving server: a naive one and a resilient one.

The naive client is what most examples show: one POST, no retry, no timeout tuning.
The resilient client adds a per-attempt timeout, retries with exponential backoff
and full jitter, honours ``Retry-After``, breaks the circuit when the endpoint is
down, and limits its own concurrency adaptively so it stops feeding a server that
is already throttling it.
"""

from __future__ import annotations

import json
import random
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


@dataclass
class ClientConfig:
    timeout: float = 0.15
    max_attempts: int = 4
    base_backoff: float = 0.02
    max_backoff: float = 0.4
    max_concurrency: int = 12
    min_concurrency: int = 1
    start_concurrency: int = 4
    breaker_threshold: int = 6
    breaker_cooldown: float = 1.0
    seed: int = 0


@dataclass
class Outcome:
    ok: bool
    attempts: int
    latency: float
    error: str = ""

    def to_dict(self) -> dict:
        return {"ok": self.ok, "attempts": self.attempts, "latency": self.latency, "error": self.error}


@dataclass
class Response:
    """One attempt's result, with everything the caller needs to classify it."""

    status: int
    body: dict | None
    error: str
    retry_after: float | None
    elapsed: float

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.body is not None and "choices" in self.body

    @property
    def retryable(self) -> bool:
        return self.status == 0 or self.status in RETRYABLE_STATUS


class AdaptiveLimiter:
    """AIMD on the in-flight count: add a slot slowly on success, halve on a 429."""

    def __init__(self, start: int = 4, low: int = 1, high: int = 12):
        self.low = low
        self.high = high
        self._limit = float(max(low, min(high, start)))
        self._in_flight = 0
        self._cv = threading.Condition()

    @property
    def limit(self) -> int:
        return max(self.low, min(self.high, int(self._limit)))

    @property
    def in_flight(self) -> int:
        with self._cv:
            return self._in_flight

    def acquire(self) -> None:
        with self._cv:
            while self._in_flight >= self.limit:
                self._cv.wait(timeout=0.5)
            self._in_flight += 1

    def release(self) -> None:
        with self._cv:
            self._in_flight = max(0, self._in_flight - 1)
            self._cv.notify()

    def on_success(self) -> None:
        with self._cv:
            self._limit = min(self.high, self._limit + 1.0 / max(self._limit, 1.0))

    def on_throttle(self) -> None:
        with self._cv:
            self._limit = max(self.low, self._limit / 2.0)
            self._cv.notify_all()


class CircuitBreaker:
    """Closed -> open after N consecutive failures, half-open after a cooldown."""

    def __init__(self, threshold: int = 6, cooldown: float = 1.0, clock=time.monotonic):
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if self.clock() - self._opened_at >= self.cooldown:
                return "half-open"
            return "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._failures = 0
                self._opened_at = None
                return
            self._failures += 1
            if self._failures >= self.threshold:
                self._opened_at = self.clock()


def backoff_delay(attempt: int, base: float, cap: float, rng: random.Random) -> float:
    """Exponential backoff with full jitter: uniform in [0, min(cap, base * 2**(attempt-1))]."""
    ceiling = min(cap, base * (2 ** max(0, attempt - 1)))
    return rng.uniform(0.0, ceiling)


def parse_retry_after(value: str | None, cap: float) -> float:
    if not value:
        return 0.0
    try:
        return min(cap, max(0.0, float(value)))
    except ValueError:
        return 0.0


def _payload(prompt: str) -> bytes:
    return json.dumps(
        {"model": "sim-1", "messages": [{"role": "user", "content": prompt}], "max_tokens": 16}
    ).encode("utf-8")


class Transport:
    """One HTTP attempt, with every failure mode the caller has to classify."""

    def __init__(self, base_url: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def post(self, prompt: str) -> Response:
        request = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=_payload(prompt),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
                elapsed = time.perf_counter() - started
                try:
                    return Response(response.status, json.loads(body), "", None, elapsed)
                except json.JSONDecodeError:
                    return Response(response.status, None, "malformed body", None, elapsed)
        except urllib.error.HTTPError as error:
            elapsed = time.perf_counter() - started
            header = error.headers.get("Retry-After") if error.headers else None
            return Response(error.code, None, f"http {error.code}", parse_retry_after(header, 10.0), elapsed)
        except (socket.timeout, TimeoutError):
            return Response(0, None, "timeout", None, time.perf_counter() - started)
        except urllib.error.URLError as error:
            return Response(0, None, f"connection error: {error.reason}", None, time.perf_counter() - started)
        except OSError as error:
            return Response(0, None, f"connection error: {error}", None, time.perf_counter() - started)


class NaiveClient:
    """One attempt. Whatever the server says, that is the answer."""

    name = "naive"

    def __init__(self, base_url: str, config: ClientConfig | None = None):
        self.config = config or ClientConfig()
        self.transport = Transport(base_url, timeout=self.config.timeout)

    def complete(self, prompt: str) -> Outcome:
        started = time.perf_counter()
        response = self.transport.post(prompt)
        return Outcome(
            ok=response.ok,
            attempts=1,
            latency=time.perf_counter() - started,
            error="" if response.ok else (response.error or f"http {response.status}"),
        )


class ResilientClient:
    """Timeout, retries with jitter, Retry-After, circuit breaker, adaptive limit."""

    name = "resilient"

    def __init__(self, base_url: str, config: ClientConfig | None = None):
        self.config = config or ClientConfig()
        self.transport = Transport(base_url, timeout=self.config.timeout)
        self.limiter = AdaptiveLimiter(
            start=self.config.start_concurrency,
            low=self.config.min_concurrency,
            high=self.config.max_concurrency,
        )
        self.breaker = CircuitBreaker(self.config.breaker_threshold, self.config.breaker_cooldown)
        self._rng = random.Random(self.config.seed)
        self._rng_lock = threading.Lock()

    def _jitter(self, attempt: int) -> float:
        with self._rng_lock:
            return backoff_delay(attempt, self.config.base_backoff, self.config.max_backoff, self._rng)

    def complete(self, prompt: str) -> Outcome:
        started = time.perf_counter()
        attempts = 0
        last_error = ""
        self.limiter.acquire()
        try:
            while attempts < self.config.max_attempts:
                if not self.breaker.allow():
                    last_error = "circuit open"
                    break
                attempts += 1
                response = self.transport.post(prompt)
                self.breaker.record(response.ok)
                if response.ok:
                    self.limiter.on_success()
                    return Outcome(True, attempts, time.perf_counter() - started)
                last_error = response.error or f"http {response.status}"
                if not response.retryable:
                    break
                if response.status == 429:
                    self.limiter.on_throttle()
                if attempts >= self.config.max_attempts:
                    break
                if response.status == 429:
                    time.sleep((response.retry_after or 0.0) + self._jitter(attempts))
                else:
                    time.sleep(self._jitter(attempts))
        finally:
            self.limiter.release()
        return Outcome(False, attempts, time.perf_counter() - started, last_error)
