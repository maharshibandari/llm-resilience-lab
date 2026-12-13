"""The benchmark's arithmetic and its end-to-end shape."""

from __future__ import annotations

import unittest

from llm_resilience_lab.benchmark import compare, run_workload
from llm_resilience_lab.client import ClientConfig, NaiveClient, ResilientClient
from llm_resilience_lab.stats import median, percentile


class StatsTest(unittest.TestCase):
    def test_percentile_of_a_known_list(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(percentile(values, 0.0), 1.0)
        self.assertEqual(percentile(values, 0.5), 3.0)
        self.assertEqual(percentile(values, 1.0), 5.0)

    def test_percentile_of_nothing_is_zero(self) -> None:
        self.assertEqual(percentile([], 0.5), 0.0)

    def test_median_of_two(self) -> None:
        self.assertEqual(median([1.0, 3.0]), 2.0)


class WorkloadTest(unittest.TestCase):
    def test_a_healthy_server_succeeds_for_both_clients(self) -> None:
        config = ClientConfig(timeout=1.0)
        naive = run_workload(
            lambda url: NaiveClient(url, config), requests=6, concurrency=3, seed=1, concurrency_limit=10
        )
        resilient = run_workload(
            lambda url: ResilientClient(url, config), requests=6, concurrency=3, seed=1, concurrency_limit=10
        )
        for run in (naive, resilient):
            self.assertEqual(run.requests, 6)
            self.assertGreaterEqual(run.success_rate, 0.5)
            self.assertGreaterEqual(run.p95, run.p50)

    def test_summary_has_every_field(self) -> None:
        config = ClientConfig(timeout=1.0)
        run = run_workload(
            lambda url: NaiveClient(url, config), requests=4, concurrency=2, seed=1, concurrency_limit=10
        )
        summary = run.summary()
        for key in (
            "client",
            "requests",
            "successes",
            "success_rate",
            "attempts",
            "attempts_per_request",
            "p50_ms",
            "p95_ms",
            "wall_time_s",
            "peak_in_flight",
            "server_requests",
        ):
            self.assertIn(key, summary)
        self.assertEqual(summary["requests"], 4)

    def test_resilient_survives_what_naive_does_not(self) -> None:
        config = ClientConfig(timeout=0.12, max_attempts=4)
        naive = run_workload(
            lambda url: NaiveClient(url, config), requests=12, concurrency=8, seed=3, concurrency_limit=3
        )
        resilient = run_workload(
            lambda url: ResilientClient(url, config), requests=12, concurrency=8, seed=3, concurrency_limit=3
        )
        self.assertGreater(resilient.success_rate, naive.success_rate)


class CompareTest(unittest.TestCase):
    def test_structure_of_a_small_comparison(self) -> None:
        result = compare(
            requests=6,
            scenarios=[{"label": "tiny", "concurrency": 4, "server_limit": 4}],
            repeats=1,
            seed=2,
            config=ClientConfig(timeout=0.5),
        )
        self.assertEqual(len(result["scenarios"]), 1)
        scenario = result["scenarios"][0]
        self.assertEqual(scenario["label"], "tiny")
        self.assertEqual(len(scenario["runs"]["naive"]), 1)
        for name in ("naive", "resilient"):
            self.assertIn("success_rate", scenario["median"][name])
            self.assertLessEqual(scenario["median"][name]["success_rate"], 1.0)
        self.assertEqual(result["config"]["requests"], 6)


if __name__ == "__main__":
    unittest.main()
