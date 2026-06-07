# agent-retry-policy

Configurable retry policy with exponential backoff and optional jitter for
flaky calls — LLM API requests, network I/O, or anything that fails
transiently. **Zero runtime dependencies**: standard library only.

## Why

LLM and HTTP APIs fail intermittently (rate limits, timeouts, 5xx). Retrying
naively (immediately, or always) makes things worse. `agent-retry-policy`
gives you a small, explicit policy object that:

- retries with **exponential backoff** (`initial_wait * multiplier ** n`),
- caps the wait with `max_wait`,
- adds **jitter** to avoid thundering-herd retries,
- retries **only the exceptions you choose** (others propagate immediately),
- lets you observe each failed attempt via a callback,
- is fully **deterministic in tests** by injecting a fake `sleep_fn`.

## Install

```bash
pip install agent-retry-policy
```

Requires Python 3.10+.

## Usage

### `execute` — wrap any call

```python
from agent_retry_policy import RetryPolicy

policy = RetryPolicy(max_attempts=3, initial_wait=1.0, multiplier=2.0)

# Retries client.messages.create up to 3 times with 1s, then 2s backoff.
result = policy.execute(client.messages.create, model="claude-3", messages=[...])
```

### Decorator

```python
@policy.retry
def call_api():
    return client.messages.create(...)

call_api()  # transparently retried according to the policy
```

### Retry only specific exceptions

By default every `Exception` is retried. Narrow it so programming errors
surface immediately:

```python
import httpx

policy = RetryPolicy(
    max_attempts=5,
    on_exceptions=(httpx.TimeoutException, httpx.HTTPStatusError),
)
```

Exceptions not listed in `on_exceptions` are re-raised on the first failure
without retrying. `KeyboardInterrupt` and `SystemExit` are never retried under
the default settings.

### Observe attempts

```python
def log_attempt(result):
    print(f"attempt {result.attempt} failed: {result.exception!r} "
          f"(waited {result.wait_seconds:.2f}s)")

policy = RetryPolicy(max_attempts=4, on_attempt=log_attempt)
```

### Runnable example (no external services)

```python
from agent_retry_policy import RetryPolicy, RetryExhausted

attempts = {"n": 0}

def flaky():
    attempts["n"] += 1
    if attempts["n"] < 3:
        raise ConnectionError("transient failure")
    return "success"

# Use sleep_fn=lambda _: None to skip real waiting in this demo.
policy = RetryPolicy(max_attempts=5, initial_wait=0.0, sleep_fn=lambda _: None)

try:
    print(policy.execute(flaky))   # -> "success" after 3 calls
except RetryExhausted as exc:
    print(f"gave up after {exc.attempts} attempts: {exc.last_exception}")
```

## API

### `RetryPolicy(max_attempts=3, *, initial_wait=1.0, max_wait=60.0, multiplier=2.0, jitter=True, on_exceptions=(Exception,), on_attempt=None, sleep_fn=None)`

| Argument | Default | Meaning |
| --- | --- | --- |
| `max_attempts` | `3` | Total attempts including the first call. Must be `>= 1`. |
| `initial_wait` | `1.0` | Seconds to wait before the **second** attempt. Must be `>= 0`. |
| `max_wait` | `60.0` | Upper bound on any single wait, in seconds. |
| `multiplier` | `2.0` | Backoff growth factor per attempt. Must be `>= 1`. |
| `jitter` | `True` | If true, add random jitter of `0`–`25%` of the computed wait. |
| `on_exceptions` | `(Exception,)` | Tuple of exception types eligible for retry. |
| `on_attempt` | `None` | Callback `AttemptResult -> None` invoked after each failed attempt. |
| `sleep_fn` | `time.sleep` | Sleep function; override for tests. |

Invalid arguments raise `ValueError` at construction time.

**Methods**

- `execute(fn, *args, **kwargs)` — call `fn` with retries; returns its result,
  or raises `RetryExhausted` when attempts run out. Non-retryable exceptions
  propagate immediately.
- `retry(fn)` — decorator form of `execute`; preserves the wrapped function's
  metadata via `functools.wraps`.
- `wait_seconds(attempt)` — the wait (in seconds) before a given 0-indexed
  attempt. `wait_seconds(0)` is always `0.0`.
- `should_retry(attempt, exception)` — whether another attempt will be made
  after `exception` on attempt number `attempt`.

### `make_retry_policy(...)`

Function-style convenience constructor that accepts the same arguments as
`RetryPolicy` and returns a configured instance.

### `AttemptResult`

Dataclass passed to `on_attempt`: `attempt` (int, 0-indexed),
`exception` (the caught exception, or `None`), `wait_seconds` (float, the wait
that preceded this attempt), and `success` (bool).

### `RetryExhausted`

Raised when all attempts fail. Attributes: `attempts` (int) and
`last_exception` (the final exception that was caught).

## Backoff schedule

With `initial_wait=1.0`, `multiplier=2.0`, `jitter=False`:

| Attempt | Wait before it |
| --- | --- |
| 0 (first call) | 0.0s |
| 1 | 1.0s |
| 2 | 2.0s |
| 3 | 4.0s |
| 4 | 8.0s |

Each wait is then clamped to `max_wait`, and jitter (when enabled) adds up to
25% on top.

## Development

Tests use only the standard-library `unittest` module — no third-party
dependencies required:

```bash
python3 -m unittest discover -s tests
```

## License

MIT — see [LICENSE](LICENSE).
