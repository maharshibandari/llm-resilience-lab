"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .benchmark import compare
from .client import ClientConfig, NaiveClient, ResilientClient
from .report import render_markdown, render_text, to_json
from .simulator import FaultServer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-resilience-lab",
        description=(
            "A local OpenAI-compatible server that fails on purpose, and two clients to run "
            "against it: a naive one and one with timeouts, jittered retries, Retry-After, a "
            "circuit breaker and an adaptive concurrency limit. No API key, no network."
        ),
    )
    parser.add_argument("--version", action="version", version=f"llm-resilience-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="benchmark both clients against the fault server")
    run.add_argument("--requests", type=int, default=60)
    run.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="in-flight requests from the caller in the oversubscribed scenario (default: 16)",
    )
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--timeout-ms", type=int, default=150)
    run.add_argument("--max-attempts", type=int, default=4)
    run.add_argument("--json", action="store_true", help="print JSON instead of a table")
    run.add_argument("--md-out", help="write a Markdown report to this path")

    demo = sub.add_parser("demo", help="one request against a server that only throttles")
    demo.add_argument("--json", action="store_true")
    return parser


def _config(args: argparse.Namespace) -> ClientConfig:
    return ClientConfig(
        timeout=args.timeout_ms / 1000.0,
        max_attempts=args.max_attempts,
        seed=args.seed,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    if args.requests < 1 or args.concurrency < 1 or args.repeats < 1:
        print("llm-resilience-lab: requests, concurrency and repeats must be at least 1", file=sys.stderr)
        return 2
    result = compare(
        requests=args.requests,
        scenarios=[
            {"label": "caller oversubscribes the server", "concurrency": args.concurrency, "server_limit": 6},
            {"label": "caller matches the server", "concurrency": 6, "server_limit": 6},
        ],
        repeats=args.repeats,
        seed=args.seed,
        config=_config(args),
    )
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(result) + "\n")
    print(to_json(result) if args.json else render_text(result))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    """One request against a server whose only fault is a concurrency limit of 1."""
    from .simulator import OK

    with FaultServer(seed=1, slots=50, concurrency_limit=1, mix={OK: 1.0}) as server:
        config = ClientConfig(timeout=0.5, max_attempts=3, seed=1)
        naive = NaiveClient(server.base_url, config).complete("hello")
        resilient = ResilientClient(server.base_url, config).complete("hello")
    payload = {
        "naive": {"ok": naive.ok, "attempts": naive.attempts, "error": naive.error},
        "resilient": {"ok": resilient.ok, "attempts": resilient.attempts, "error": resilient.error},
    }
    if args.json:
        print(to_json(payload))
    else:
        print(f"naive     ok={payload['naive']['ok']} attempts={payload['naive']['attempts']}")
        print(f"resilient ok={payload['resilient']['ok']} attempts={payload['resilient']['attempts']}")
        print("both clients hit the same endpoint; only the client changed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    return _cmd_demo(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
