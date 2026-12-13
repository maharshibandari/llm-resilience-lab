"""Run both clients against the fault server and print what each one did.

    python3 examples/try_it.py

Change the numbers at the top and run it again: this is the whole experiment.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_resilience_lab import ClientConfig, FaultServer, NaiveClient, ResilientClient

REQUESTS = 24
IN_FLIGHT = 8
TIMEOUT_MS = 150
SERVER_LIMIT = 3


def exercise(name: str, factory) -> None:
    prompts = [f"request {index}" for index in range(REQUESTS)]
    with FaultServer(seed=7, concurrency_limit=SERVER_LIMIT) as server:
        client = factory(server.base_url)
        with ThreadPoolExecutor(max_workers=IN_FLIGHT) as pool:
            outcomes = list(pool.map(client.complete, prompts))
        ok = sum(1 for outcome in outcomes if outcome.ok)
        attempts = sum(outcome.attempts for outcome in outcomes)
        errors: dict[str, int] = {}
        for outcome in outcomes:
            if not outcome.ok:
                errors[outcome.error] = errors.get(outcome.error, 0) + 1
        print(f"{name:10} {ok}/{len(outcomes)} ok, {attempts} attempts, peak in flight {server.peak_in_flight}")
        for error, count in sorted(errors.items(), key=lambda item: -item[1]):
            print(f"           {count:2} x {error}")


def main() -> int:
    config = ClientConfig(timeout=TIMEOUT_MS / 1000.0, max_attempts=4)
    print(f"{REQUESTS} requests, {IN_FLIGHT} in flight, server limit {SERVER_LIMIT}, timeout {TIMEOUT_MS} ms\n")
    exercise("naive", lambda url: NaiveClient(url, config))
    print()
    exercise("resilient", lambda url: ResilientClient(url, config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
