"""The fault server: the plan, the responses, and the throttle."""

from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request

from llm_resilience_lab.simulator import (
    OK,
    RATE_LIMIT,
    RESET,
    SERVER_ERROR,
    SLOW,
    FaultPlan,
    FaultServer,
)

from .helpers import post


class FaultPlanTest(unittest.TestCase):
    def test_the_same_seed_gives_the_same_plan(self) -> None:
        first = FaultPlan.build(seed=11, count=50)
        second = FaultPlan.build(seed=11, count=50)
        self.assertEqual(first.slots, second.slots)
        self.assertEqual(first.latency_ms, second.latency_ms)

    def test_a_different_seed_changes_the_plan(self) -> None:
        self.assertNotEqual(FaultPlan.build(seed=1, count=50).slots, FaultPlan.build(seed=2, count=50).slots)

    def test_mix_is_respected_over_many_slots(self) -> None:
        plan = FaultPlan.build(seed=3, count=1000, mix={OK: 0.9, SERVER_ERROR: 0.1})
        share = plan.slots.count(SERVER_ERROR) / len(plan.slots)
        self.assertAlmostEqual(share, 0.1, delta=0.03)

    def test_take_hands_out_slots_in_order_and_wraps(self) -> None:
        plan = FaultPlan(slots=[OK, SERVER_ERROR], retry_after=[0, 1], latency_ms=[1, 2])
        self.assertEqual(plan.take()[0], OK)
        self.assertEqual(plan.take()[0], SERVER_ERROR)
        self.assertEqual(plan.take()[0], OK)
        self.assertEqual(plan.served, 3)

    def test_rate_limit_slots_carry_a_retry_after(self) -> None:
        plan = FaultPlan.build(seed=5, count=200, mix={OK: 0.5, RATE_LIMIT: 0.5})
        retry_values = {plan.retry_after[i] for i, slot in enumerate(plan.slots) if slot == RATE_LIMIT}
        self.assertTrue(retry_values <= {1, 2})
        self.assertTrue(retry_values)


class ServerTest(unittest.TestCase):
    def test_a_healthy_server_returns_a_completion(self) -> None:
        with FaultServer(seed=1, slots=10, mix={OK: 1.0}) as server:
            status, body = post(server.base_url, "hello")
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    def test_a_server_error_comes_back_as_500(self) -> None:
        with FaultServer(seed=1, slots=10, mix={SERVER_ERROR: 1.0}) as server:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                post(server.base_url, "hello")
        self.assertEqual(caught.exception.code, 500)

    def test_rate_limit_carries_retry_after(self) -> None:
        with FaultServer(seed=1, slots=10, mix={RATE_LIMIT: 1.0}) as server:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                post(server.base_url, "hello")
        self.assertEqual(caught.exception.code, 429)
        self.assertIn(caught.exception.headers.get("Retry-After"), {"1", "2"})

    def test_the_throttle_answers_429_when_too_many_are_in_flight(self) -> None:
        with FaultServer(seed=1, slots=10, mix={OK: 1.0}, concurrency_limit=0) as server:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                post(server.base_url, "hello")
        self.assertEqual(caught.exception.code, 429)
        self.assertEqual(caught.exception.headers.get("Retry-After"), "0")

    def test_a_malformed_body_is_not_valid_json(self) -> None:
        from llm_resilience_lab.simulator import MALFORMED

        with FaultServer(seed=1, slots=10, mix={MALFORMED: 1.0}) as server:
            with self.assertRaises(json.JSONDecodeError):
                post(server.base_url, "hello")

    def test_a_reset_leaves_the_client_with_no_response(self) -> None:
        from llm_resilience_lab.client import Transport

        with FaultServer(seed=1, slots=10, mix={RESET: 1.0}) as server:
            response = Transport(server.base_url, timeout=1.0).post("hello")
        self.assertEqual(response.status, 0)
        self.assertFalse(response.ok)
        self.assertTrue(response.retryable)

    def test_unknown_path_is_404(self) -> None:
        with FaultServer(seed=1, slots=10, mix={OK: 1.0}) as server:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                post(server.base_url, "hello", path="/v1/embeddings")
        self.assertEqual(caught.exception.code, 404)

    def test_a_slow_response_takes_longer_than_a_fast_one(self) -> None:
        import time

        with FaultServer(seed=1, slots=10, mix={SLOW: 1.0}) as server:
            started = time.perf_counter()
            post(server.base_url, "hello")
            elapsed = time.perf_counter() - started
        self.assertGreater(elapsed, 0.25)

    def test_in_flight_is_released_after_a_request(self) -> None:
        with FaultServer(seed=1, slots=10, mix={OK: 1.0}) as server:
            post(server.base_url, "hello")
            self.assertEqual(server.peak_in_flight, 1)


if __name__ == "__main__":
    unittest.main()
