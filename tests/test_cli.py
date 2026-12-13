"""The command line."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest

from llm_resilience_lab.cli import main


def run_cli(argv: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(io.StringIO()):
        code = main(argv)
    return code, buffer.getvalue()


class CliTest(unittest.TestCase):
    def test_run_prints_a_table(self) -> None:
        code, output = run_cli(["run", "--requests", "6", "--repeats", "1", "--concurrency", "4"])
        self.assertEqual(code, 0)
        self.assertIn("success rate", output)
        self.assertIn("naive", output)
        self.assertIn("resilient", output)

    def test_run_json_has_both_scenarios(self) -> None:
        code, output = run_cli(["run", "--requests", "6", "--repeats", "1", "--json"])
        payload = json.loads(output)
        self.assertEqual(code, 0)
        self.assertEqual(len(payload["scenarios"]), 2)
        self.assertEqual(payload["scenarios"][0]["runs"]["naive"][0]["requests"], 6)

    def test_markdown_report_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.md")
            code, _ = run_cli(["run", "--requests", "4", "--repeats", "1", "--md-out", path])
            self.assertEqual(code, 0)
            text = open(path, encoding="utf-8").read()
        self.assertIn("# Benchmark results", text)
        self.assertIn("| metric | naive | resilient |", text)

    def test_zero_requests_is_rejected(self) -> None:
        self.assertEqual(run_cli(["run", "--requests", "0"])[0], 2)

    def test_demo_prints_both_clients(self) -> None:
        code, output = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("naive", output)
        self.assertIn("resilient", output)

    def test_demo_json(self) -> None:
        code, output = run_cli(["demo", "--json"])
        payload = json.loads(output)
        self.assertEqual(code, 0)
        self.assertIn("attempts", payload["naive"])


if __name__ == "__main__":
    unittest.main()
