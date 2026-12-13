"""llm-resilience-lab: a fault-injecting OpenAI-compatible server and resilient clients.

    from llm_resilience_lab import FaultServer, ResilientClient, ClientConfig

    with FaultServer(seed=7) as server:
        client = ResilientClient(server.base_url, ClientConfig(timeout=0.15))
        outcome = client.complete("hello")
        print(outcome.ok, outcome.attempts)
"""

from __future__ import annotations

from .benchmark import Run, compare, run_workload
from .client import AdaptiveLimiter, CircuitBreaker, ClientConfig, NaiveClient, Outcome, ResilientClient
from .simulator import FaultPlan, FaultServer

__version__ = "1.0.0"

__all__ = [
    "AdaptiveLimiter",
    "CircuitBreaker",
    "ClientConfig",
    "FaultPlan",
    "FaultServer",
    "NaiveClient",
    "Outcome",
    "ResilientClient",
    "Run",
    "compare",
    "run_workload",
    "__version__",
]
