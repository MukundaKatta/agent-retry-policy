# agent-retry-policy

Retry policy objects for LLM agent error handling. Define reusable strategies with exponential backoff and optional jitter, driven through a stateful `RetryState`.

## Install

```bash
pip install agent-retry-policy
```

## Usage

```python
import time
from agent_retry_policy import RetryPolicy, RetryState

policy = RetryPolicy(max_attempts=4, base_delay=1.0, backoff_factor=2.0)
state = RetryState(policy)

while True:
    try:
        result = call_llm()
        break
    except Exception:
        if not state.next():
            raise  # exhausted
        time.sleep(state.delay())
```

## Factories

```python
RetryPolicy.no_retry()           # single attempt, no retry
RetryPolicy.linear(3, 2.0)       # 3 attempts, constant 2s delay
RetryPolicy.exponential(5)       # 5 attempts, doubling delay with jitter
```

## RetryPolicy fields

| Field | Default | Description |
|-------|---------|-------------|
| `max_attempts` | 3 | Total attempts (including first) |
| `base_delay` | 1.0s | Delay before first retry |
| `max_delay` | 60.0s | Ceiling on computed delay |
| `backoff_factor` | 2.0 | Multiplier per retry |
| `jitter` | True | Add random jitter |

## RetryState methods

| Method | Description |
|--------|-------------|
| `.next()` | Advance attempt counter, return True if retry available |
| `.delay()` | Recommended wait before next attempt |
| `.reset()` | Reset to initial state |
| `.remaining()` | Retries still available |
| `.is_exhausted()` | True if no more retries |
| `.attempt` | Attempts completed so far |

## License

MIT
