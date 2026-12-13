"""Run a workload against the fault server with both clients and compare them."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .client import ClientConfig, NaiveClient, Outcome, ResilientClient
from .simulator import FaultServer
from .stats import percentile


@dataclass
class Run:
    client: str
    outcomes: list[Outcome]
    wall_time: float
    peak_in_flight: int
    served: int

    @property
    def requests(self) -> int:
        return len(self.outcomes)

    @property
    def successes(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.ok)

    @property
    def success_rate(self) -> float:
        return self.successes / self.requests if self.requests else 0.0

    @property
    def attempts(self) -> int:
        return sum(outcome.attempts for outcome in self.outcomes)

    @property
    def attempts_per_request(self) -> float:
        return self.attempts / self.requests if self.requests else 0.0

    @property
    def failed_attempts(self) -> int:
        return self.attempts - self.successes

    def latencies(self) -> list[float]:
        return [outcome.latency for outcome in self.outcomes if outcome.ok]

    @property
    def p50(self) -> float:
        return percentile(self.latencies(), 0.50)

    @property
    def p95(self) -> float:
        return percentile(self.latencies(), 0.95)

    def summary(self) -> dict:
        return {
            "client": self.client,
            "requests": self.requests,
            "successes": self.successes,
            "success_rate": round(self.success_rate, 4),
            "attempts": self.attempts,
            "attempts_per_request": round(self.attempts_per_request, 3),
            "failed_attempts": self.failed_attempts,
            "p50_ms": round(self.p50 * 1000, 1),
            "p95_ms": round(self.p95 * 1000, 1),
            "wall_time_s": round(self.wall_time, 3),
            "peak_in_flight": self.peak_in_flight,
            "server_requests": self.served,
        }


def run_workload(
    client_factory,
    *,
    requests: int,
    concurrency: int,
    seed: int = 7,
    slots: int = 4000,
    concurrency_limit: int = 6,
) -> Run:
    """Start a fresh fault server, fire ``requests`` calls, and measure."""
    prompts = [f"request {index}" for index in range(requests)]
    import time

    with FaultServer(seed=seed, slots=slots, concurrency_limit=concurrency_limit) as server:
        client = client_factory(server.base_url)
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            outcomes = list(pool.map(client.complete, prompts))
        wall = time.perf_counter() - started
        return Run(
            client=getattr(client, "name", "client"),
            outcomes=outcomes,
            wall_time=wall,
            peak_in_flight=server.peak_in_flight,
            served=server.served,
        )


DEFAULT_SCENARIOS = [
    {"label": "caller oversubscribes the server", "concurrency": 16, "server_limit": 6},
    {"label": "caller matches the server", "concurrency": 6, "server_limit": 6},
]


def compare(
    *,
    requests: int = 60,
    scenarios: list[dict] | None = None,
    repeats: int = 3,
    seed: int = 7,
    config: ClientConfig | None = None,
) -> dict:
    """Run both clients against each scenario, ``repeats`` times, and keep every number."""
    config = config or ClientConfig()
    scenarios = scenarios or DEFAULT_SCENARIOS
    scenario_results = []
    for scenario in scenarios:
        results: dict[str, list[dict]] = {"naive": [], "resilient": []}
        for _ in range(repeats):
            naive = run_workload(
                lambda url: NaiveClient(url, config),
                requests=requests,
                concurrency=scenario["concurrency"],
                seed=seed,
                concurrency_limit=scenario["server_limit"],
            )
            resilient = run_workload(
                lambda url: ResilientClient(url, config),
                requests=requests,
                concurrency=scenario["concurrency"],
                seed=seed,
                concurrency_limit=scenario["server_limit"],
            )
            results["naive"].append(naive.summary())
            results["resilient"].append(resilient.summary())
        scenario_results.append(
            {
                "label": scenario["label"],
                "concurrency": scenario["concurrency"],
                "server_limit": scenario["server_limit"],
                "runs": results,
                "median": _medians(results),
            }
        )

    return {
        "config": {
            "requests": requests,
            "repeats": repeats,
            "client_timeout_ms": round(config.timeout * 1000),
            "max_attempts": config.max_attempts,
        },
        "scenarios": scenario_results,
    }


MEDIAN_KEYS = ("success_rate", "attempts_per_request", "p50_ms", "p95_ms", "wall_time_s")


def _medians(results: dict[str, list[dict]]) -> dict[str, dict[str, float]]:
    def median_of(runs: list[dict], key: str) -> float:
        values = sorted(run[key] for run in runs)
        middle = len(values) // 2
        if len(values) % 2:
            return float(values[middle])
        return (values[middle - 1] + values[middle]) / 2.0

    return {name: {key: median_of(runs, key) for key in MEDIAN_KEYS} for name, runs in results.items()}
