"""Shared helpers for the test suite."""

from __future__ import annotations

import json
import urllib.error
import urllib.request


def post(base_url: str, prompt: str, path: str = "/v1/chat/completions", timeout: float = 2.0):
    """One request, raising the way urllib does, so tests can assert on it."""
    payload = json.dumps({"model": "sim-1", "messages": [{"role": "user", "content": prompt}]}).encode()
    request = urllib.request.Request(
        base_url + path, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        error.read()
        raise
