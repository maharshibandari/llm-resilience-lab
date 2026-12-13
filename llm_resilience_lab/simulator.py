"""A local OpenAI-compatible endpoint that fails on purpose.

The point is to test what your client does when the other side misbehaves, without
paying a provider and without waiting for a real outage. The server:

* answers ``POST /v1/chat/completions`` with a canned completion;
* returns 500, a malformed body, a slow response, or a dropped connection on a
  schedule fixed by a seed, so a rerun injects the same faults;
* throttles above a concurrency limit with 429 and a ``Retry-After`` header, the
  way a real rate limiter does.

Everything is standard library: ``http.server``, ``threading``, ``json``.
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OK = "ok"
RATE_LIMIT = "rate_limit"
SERVER_ERROR = "server_error"
SLOW = "slow"
MALFORMED = "malformed"
RESET = "reset"

RETRYABLE = {RATE_LIMIT, SERVER_ERROR, SLOW, MALFORMED, RESET}

DEFAULT_MIX = {OK: 0.78, SERVER_ERROR: 0.08, MALFORMED: 0.04, SLOW: 0.06, RESET: 0.04}

LATENCY_MS = {OK: (6, 18), RATE_LIMIT: (1, 3), SERVER_ERROR: (1, 3), MALFORMED: (2, 6), SLOW: (280, 340)}


@dataclass
class FaultPlan:
    """A fixed list of faults, handed out in arrival order."""

    slots: list[str]
    retry_after: list[int]
    latency_ms: list[int]
    _next: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def build(cls, seed: int, count: int, mix: dict[str, float] | None = None) -> "FaultPlan":
        mix = mix or DEFAULT_MIX
        rng = random.Random(seed)
        names = list(mix)
        weights = [mix[name] for name in names]
        slots = rng.choices(names, weights=weights, k=count)
        retry_after = [rng.choice((1, 2)) if slot == RATE_LIMIT else 0 for slot in slots]
        latency = []
        for slot in slots:
            low, high = LATENCY_MS.get(slot, (2, 6))
            latency.append(rng.randint(low, high))
        return cls(slots=slots, retry_after=retry_after, latency_ms=latency)

    def take(self) -> tuple[str, int, int]:
        with self._lock:
            index = self._next % len(self.slots)
            self._next += 1
        return self.slots[index], self.retry_after[index], self.latency_ms[index]

    @property
    def served(self) -> int:
        with self._lock:
            return self._next


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        """A dropped connection is part of the experiment; keep stderr clean."""
        return


class FaultServer:
    """Threaded HTTP server that speaks just enough of the chat completions API."""

    def __init__(
        self,
        seed: int = 7,
        slots: int = 4000,
        concurrency_limit: int = 6,
        mix: dict[str, float] | None = None,
        port: int = 0,
    ):
        self.plan = FaultPlan.build(seed, slots, mix)
        self.concurrency_limit = concurrency_limit
        self._in_flight = 0
        self._peak_in_flight = 0
        self._lock = threading.Lock()
        self._httpd = _Server(("127.0.0.1", port), _Handler)
        self._httpd.owner = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    # -- lifecycle -------------------------------------------------------
    def start(self) -> "FaultServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "FaultServer":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    # -- counters --------------------------------------------------------
    def enter(self) -> bool:
        """Register an in-flight request. False means over the limit."""
        with self._lock:
            self._in_flight += 1
            self._peak_in_flight = max(self._peak_in_flight, self._in_flight)
            return self._in_flight <= self.concurrency_limit

    def leave(self) -> None:
        with self._lock:
            self._in_flight -= 1

    @property
    def peak_in_flight(self) -> int:
        with self._lock:
            return self._peak_in_flight

    @property
    def served(self) -> int:
        return self.plan.served


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FaultServer/1.0"

    def log_message(self, *args) -> None:  # keep the benchmark output readable
        return

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        owner: FaultServer = self.server.owner  # type: ignore[attr-defined]

        if not self.path.startswith("/v1/chat/completions"):
            self._send_json(404, {"error": {"message": "unknown path"}})
            return

        allowed = owner.enter()
        try:
            if not allowed:
                # the server's own limiter, not the scripted plan
                self._send_json(
                    429,
                    {"error": {"message": "too many concurrent requests"}},
                    extra_headers={"Retry-After": "0"},
                )
                return

            fault, retry_after, latency_ms = owner.plan.take()
            time.sleep(latency_ms / 1000.0)

            if fault == OK:
                self._send_json(200, _completion("ok"))
            elif fault == RATE_LIMIT:
                self._send_json(
                    429,
                    {"error": {"message": "rate limited"}},
                    extra_headers={"Retry-After": str(retry_after)},
                )
            elif fault == SERVER_ERROR:
                self._send_json(500, {"error": {"message": "upstream error"}})
            elif fault == SLOW:
                self._send_json(200, _completion("slow"))
            elif fault == MALFORMED:
                self._send_raw(200, '{"choices": [{"message": {"content": "trunc')
            elif fault == RESET:
                self.close_connection = True
                return
        finally:
            owner.leave()

    # -- helpers ---------------------------------------------------------
    def _send_raw(self, status: int, body: str, extra_headers: dict[str, str] | None = None) -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            # the client gave up first, which is a result, not an error
            self.close_connection = True

    def _send_json(self, status: int, body: dict, extra_headers: dict[str, str] | None = None) -> None:
        self._send_raw(status, json.dumps(body), extra_headers)


def _completion(text: str) -> dict:
    return {
        "id": "chatcmpl-sim",
        "object": "chat.completion",
        "model": "sim-1",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
    }
