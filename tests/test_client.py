"""The client's parts, and the two clients against a real fault server."""

from __future__ import annotations

import random
import unittest

from llm_resilience_lab.client import (
    AdaptiveLimiter,
    CircuitBreaker,
    ClientConfig,
    NaiveClient,
    ResilientClient,
    backoff_delay,
    parse_retry_after,
)
from llm_resilience_lab.simulator import OK, SERVER_ERROR, SLOW, FaultPlan, FaultServer


class BackoffTest(unittest.TestCase):
    def test_delay_is_bounded_by_the_ceiling(self) -> None:
        rng = random.Random(1)
        for attempt in range(1, 8):
            delay = backoff_delay(attempt, base=0.02, cap=0.4, rng=rng)
            self.assertGreaterEqual(delay, 0.0)
            self.assertLessEqual(delay, 0.4)

    def test_the_ceiling_doubles_with_each_attempt(self) -> None:
        rng = random.Random(1)
        first = max(backoff_delay(1, 0.02, 1.0, rng) for _ in range(200))
        third = max(backoff_delay(3, 0.02, 1.0, rng) for _ in range(200))
        self.assertGreater(third, first)

    def test_jitter_spreads_the_delay(self) -> None:
        rng = random.Random(1)
        values = {round(backoff_delay(4, 0.02, 0.4, rng), 4) for _ in range(20)}
        self.assertGreater(len(values), 10)

    def test_retry_after_parsing(self) -> None:
        self.assertEqual(parse_retry_after("2", 10.0), 2.0)
        self.assertEqual(parse_retry_after(" 3 ", 10.0), 3.0)
        self.assertEqual(parse_retry_after("99", 1.0), 1.0)
        self.assertEqual(parse_retry_after("soon", 10.0), 0.0)
        self.assertEqual(parse_retry_after(None, 10.0), 0.0)


class LimiterTest(unittest.TestCase):
    def test_starts_at_the_configured_limit(self) -> None:
        self.assertEqual(AdaptiveLimiter(start=4, low=1, high=8).limit, 4)

    def test_successes_raise_the_limit_slowly(self) -> None:
        limiter = AdaptiveLimiter(start=2, low=1, high=8)
        for _ in range(20):
            limiter.on_success()
        self.assertGreater(limiter.limit, 2)
        self.assertLessEqual(limiter.limit, 8)

    def test_a_throttle_halves_the_limit(self) -> None:
        limiter = AdaptiveLimiter(start=8, low=1, high=16)
        limiter.on_throttle()
        self.assertEqual(limiter.limit, 4)

    def test_the_limit_never_goes_below_one(self) -> None:
        limiter = AdaptiveLimiter(start=2, low=1, high=8)
        for _ in range(10):
            limiter.on_throttle()
        self.assertEqual(limiter.limit, 1)

    def test_the_limit_never_goes_above_the_ceiling(self) -> None:
        limiter = AdaptiveLimiter(start=3, low=1, high=4)
        for _ in range(200):
            limiter.on_success()
        self.assertEqual(limiter.limit, 4)

    def test_acquire_and_release_track_in_flight(self) -> None:
        limiter = AdaptiveLimiter(start=2, low=1, high=2)
        limiter.acquire()
        limiter.acquire()
        self.assertEqual(limiter.in_flight, 2)
        limiter.release()
        self.assertEqual(limiter.in_flight, 1)


class BreakerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 100.0
        self.breaker = CircuitBreaker(threshold=2, cooldown=1.0, clock=lambda: self.now)

    def test_starts_closed(self) -> None:
        self.assertEqual(self.breaker.state, "closed")
        self.assertTrue(self.breaker.allow())

    def test_opens_after_the_threshold(self) -> None:
        self.breaker.record(False)
        self.assertEqual(self.breaker.state, "closed")
        self.breaker.record(False)
        self.assertEqual(self.breaker.state, "open")
        self.assertFalse(self.breaker.allow())

    def test_a_success_resets_the_counter(self) -> None:
        self.breaker.record(False)
        self.breaker.record(True)
        self.breaker.record(False)
        self.assertEqual(self.breaker.state, "closed")

    def test_half_open_after_the_cooldown(self) -> None:
        self.breaker.record(False)
        self.breaker.record(False)
        self.now += 1.5
        self.assertEqual(self.breaker.state, "half-open")
        self.assertTrue(self.breaker.allow())

    def test_a_success_in_half_open_closes_it(self) -> None:
        self.breaker.record(False)
        self.breaker.record(False)
        self.now += 1.5
        self.breaker.record(True)
        self.assertEqual(self.breaker.state, "closed")


class NaiveClientTest(unittest.TestCase):
    def test_succeeds_on_a_healthy_server(self) -> None:
        with FaultServer(seed=1, slots=5, mix={OK: 1.0}) as server:
            outcome = NaiveClient(server.base_url, ClientConfig(timeout=1.0)).complete("hi")
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.attempts, 1)

    def test_gives_up_after_one_attempt(self) -> None:
        with FaultServer(seed=1, slots=5, mix={SERVER_ERROR: 1.0}) as server:
            outcome = NaiveClient(server.base_url, ClientConfig(timeout=1.0)).complete("hi")
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.attempts, 1)
        self.assertIn("500", outcome.error)

    def test_times_out_on_a_slow_response(self) -> None:
        with FaultServer(seed=1, slots=5, mix={SLOW: 1.0}) as server:
            outcome = NaiveClient(server.base_url, ClientConfig(timeout=0.05)).complete("hi")
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.error, "timeout")


class ResilientClientTest(unittest.TestCase):
    def _server(self, slots: list[str]) -> FaultServer:
        server = FaultServer(seed=1, slots=len(slots), mix={OK: 1.0}, concurrency_limit=10)
        server.plan = FaultPlan(slots=slots, retry_after=[0] * len(slots), latency_ms=[1] * len(slots))
        return server

    def test_retries_once_and_succeeds(self) -> None:
        server = self._server([SERVER_ERROR, OK])
        with server:
            outcome = ResilientClient(server.base_url, ClientConfig(timeout=1.0, max_attempts=3)).complete("hi")
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.attempts, 2)

    def test_gives_up_after_max_attempts(self) -> None:
        server = self._server([SERVER_ERROR] * 8)
        with server:
            outcome = ResilientClient(server.base_url, ClientConfig(timeout=1.0, max_attempts=3)).complete("hi")
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.attempts, 3)

    def test_a_throttle_lowers_the_limit(self) -> None:
        from llm_resilience_lab.simulator import RATE_LIMIT

        server = self._server([RATE_LIMIT, OK])
        client = ResilientClient(server.base_url, ClientConfig(timeout=1.0, max_attempts=3, start_concurrency=8))
        with server:
            before = client.limiter.limit
            outcome = client.complete("hi")
        self.assertTrue(outcome.ok)
        self.assertLess(client.limiter.limit, before)

    def test_honours_retry_after(self) -> None:
        import time

        from llm_resilience_lab.simulator import RATE_LIMIT

        server = self._server([RATE_LIMIT, OK])
        server.plan.retry_after = [1, 0]
        with server:
            started = time.perf_counter()
            outcome = ResilientClient(server.base_url, ClientConfig(timeout=1.0, max_attempts=3, max_backoff=1.0)).complete("hi")
            elapsed = time.perf_counter() - started
        self.assertTrue(outcome.ok)
        self.assertGreaterEqual(elapsed, 0.9)

    def test_an_open_circuit_fails_fast(self) -> None:
        server = self._server([SERVER_ERROR] * 20)
        client = ResilientClient(
            server.base_url,
            ClientConfig(timeout=1.0, max_attempts=2, breaker_threshold=1, breaker_cooldown=5.0),
        )
        with server:
            client.complete("hi")
            outcome = client.complete("hi")
        self.assertFalse(outcome.ok)
        self.assertIn("circuit", outcome.error)


if __name__ == "__main__":
    unittest.main()
