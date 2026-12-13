# llm-resilience-lab

**Test what your LLM client does when the API misbehaves, without an API key.**

![The benchmark: a naive client at 15% success and a resilient one at 97%](docs/demo.png)

[![CI](https://github.com/maharshibandari/llm-resilience-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/maharshibandari/llm-resilience-lab/actions/workflows/ci.yml) ![MIT licence](https://img.shields.io/badge/licence-MIT-blue) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

| | |
| --- | --- |
| **What it is** | A local OpenAI-compatible server that fails on purpose (500s, malformed bodies, slow responses, dropped connections, 429 with `Retry-After`), and two clients to run against it: a naive one, and one with a timeout, jittered retries, a circuit breaker and an adaptive concurrency limit. |
| **Headline result** | With the caller oversubscribing the server: naive **15%** success, resilient **97%** at 1.20 attempts per request. With the caller matching the server: **87%** against **97%**. |
| **Stack** | Python 3.10+, standard library only. No API key, no network, no dependencies. |
| **Tests** | 50 tests; CI runs them on Python 3.10 and 3.12, then runs the benchmark. |
| **Where to start** | [Quickstart](#quickstart) - two commands from a clean clone. |

## The problem

Every LLM example in a blog post looks like this: build the request, call the API,
read `choices[0].message.content`. In production the same call returns 429 for four
seconds, times out on a slow completion, sends back a body that stops mid-JSON, or
drops the connection. What your code does then is a design decision, and it is
usually untested because testing it means either paying a provider to fail or
waiting for a real outage.

This gives you a server that fails on demand, in the same shape as the real API,
and measures the difference between the client you probably wrote and one that
survives.

## Quickstart

```bash
git clone https://github.com/maharshibandari/llm-resilience-lab
cd llm-resilience-lab

python3 -m llm_resilience_lab demo    # one request each, against a server that throttles
python3 -m llm_resilience_lab run     # the full comparison, about four seconds
```

No install, no key, no network. `run --json` prints the same numbers as JSON, and
`run --md-out bench/results.md` writes the Markdown table.

There is also a 40-line example you can edit and rerun:

```bash
$ python3 examples/try_it.py
24 requests, 8 in flight, server limit 3, timeout 150 ms

naive      3/24 ok, 24 attempts, peak in flight 4
           21 x http 429

resilient  24/24 ok, 32 attempts, peak in flight 4
```

## What it measures

```
caller oversubscribes the server (16 in flight, server limit 6)
metric                  naive    resilient
--------------------    -----    ---------
success rate            15%      97%
attempts per request    1.00     1.20
p50 latency (ms)        16       17
p95 latency (ms)        18       193
wall time (s)           0.16     0.39
```

Two configurations are measured, because a client that only wins when the caller
behaves badly would be a strawman:

| configuration | naive | resilient |
| --- | ---: | ---: |
| caller oversubscribes the server (16 in flight, limit 6) | 15% | 97% |
| caller matches the server (6 in flight, limit 6) | 87% | 97% |

The second row is the honest one: when the caller already behaves, the naive client
gets most of the way there, and the resilient client pays for its retries in
latency (p95 41 ms against 18 ms). The resilient client is insurance, not a
free win.

## The two clients

| | naive | resilient |
| --- | --- | --- |
| Per-attempt timeout | yes | yes |
| Retries | no | up to 4, exponential backoff with full jitter |
| `Retry-After` | ignored | honoured, capped |
| Malformed body | fails | retried |
| Circuit breaker | no | opens after 6 consecutive failures, half-open after 1 s |
| Own concurrency limit | none | AIMD: starts at 4, +1 slot per success, halves on a 429 |

Both use the same `Transport`, so the only difference between them is the policy.

## Using it on your own client

The server is a normal object you can point your own code at:

```python
from llm_resilience_lab import FaultServer
import openai

with FaultServer(seed=7, concurrency_limit=6) as server:
    client = openai.OpenAI(base_url=server.base_url + "/v1", api_key="not-needed")
    try:
        print(client.chat.completions.create(model="sim-1", messages=[{"role": "user", "content": "hi"}]))
    except Exception as error:
        print("your client did this:", type(error).__name__, error)
```

The endpoint is `POST /v1/chat/completions` and it returns a real completion body,
so anything that speaks that shape works: the OpenAI SDK, LangChain, your own
`requests` wrapper. Swap `openai` for whatever you already use.

## Numbers

Measured by `python3 -m llm_resilience_lab run --repeats 3` on this machine; the
full table, including every individual run, is in
[`bench/results.md`](bench/results.md).

| | |
| --- | --- |
| Success rate, caller oversubscribing | naive **15%**, resilient **97%** |
| Success rate, caller matched to the server | naive **87%**, resilient **97%** |
| Attempts per request, resilient | **1.20** oversubscribing, **1.15** matched |
| p95 latency, resilient | **193 ms** oversubscribing (retries), **41 ms** matched |
| Requests | 60 per run, 3 runs per configuration, ~3.5 s for the whole table |

What those numbers do and do not say:

- Both clients meet the same scripted faults (fixed seed) and the same server
  concurrency limit. The gap is the client policy and nothing else.
- The scripted mix is 8% 500s, 4% malformed bodies, 6% slow responses, 4% dropped
  connections, 78% OK. That mix is a guess at a bad afternoon, not a measurement of
  any provider.
- Latency is dominated by the scripted sleeps (6-18 ms for a good response,
  280-340 ms for a slow one), so read the shape (p95 against p50) and not the
  absolute milliseconds.
- The throttle depends on timing, so runs move by a few points. The table is a
  median and every run is published next to it.

## What it does not do

- **It is not a real provider.** No TLS, no HTTP/2, no streaming SSE, no
  provider-specific quirks (partial JSON in a stream, tool-call fragments, token
  accounting errors). Those are the next faults I would add.
- **It is not a load test.** 60 requests from one process measures client policy,
  not throughput. The server is a `ThreadingHTTPServer` with a Python GIL.
- **The scripted mix is invented.** Nothing here tells you how often a real provider
  returns 500.
- **No retry budget.** Real systems cap retries as a fraction of traffic (the Google
  SRE model) so a partial outage cannot be amplified. This client retries per
  request.
- **No hedging.** A hedged request (fire a second copy after p95, take the first
  answer) beats retries on tail latency; it is not implemented.
- **No metrics export.** Counters live in the run summary. OpenTelemetry is not wired
  in.

What production-grade would need, in the order I would do it: SSE streaming with
truncation faults; a retry budget across requests; request hedging; OpenTelemetry
export so the breaker and limiter states are visible in production; and a mode that
proxies to a real sandbox endpoint so the same tests run against the provider's own
fault behaviour.

## Tests

```bash
python3 -m unittest discover -s tests -t .   # 50 tests, no install, about 3.4 s
```

The suite covers the fault plan (same seed, same faults; the mix holds; slots are
handed out in order), every server response (200, 500, 429 with `Retry-After`,
malformed body, dropped connection, 404, the concurrency throttle), the backoff
bounds and jitter, `Retry-After` parsing, the limiter's AIMD arithmetic, the
breaker's four transitions, both clients end to end against a real socket, and the
benchmark's arithmetic. CI runs it on Python 3.10 and 3.12, then runs the benchmark
and asserts the resilient client does at least as well as the naive one.

## Library use

```python
from llm_resilience_lab import ClientConfig, FaultServer, ResilientClient

with FaultServer(seed=7) as server:
    client = ResilientClient(server.base_url, ClientConfig(timeout=0.15, max_attempts=4))
    outcome = client.complete("hello")
    print(outcome.ok, outcome.attempts, outcome.latency)
```

## Layout

```
llm_resilience_lab/   simulator.py (fault plan + server), client.py (transport,
                      limiter, breaker, both clients), benchmark.py, report.py, cli.py
bench/results.md      the committed benchmark output
examples/try_it.py    both clients against the fault server, in 40 lines
tests/                unittest suite
```

## Licence

MIT.
