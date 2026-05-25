# agent-retry-policy

Configurable retry policy with exponential backoff for LLM API calls. Zero dependencies.

## Install

```bash
pip install agent-retry-policy
```

## Usage

```python
from agent_retry_policy import RetryPolicy

policy = RetryPolicy(max_attempts=3, initial_wait=1.0, multiplier=2.0)

result = policy.execute(client.messages.create, model=..., messages=...)
```

## Decorator

```python
@policy.retry
def call_api():
    return client.messages.create(...)
```

## Zero dependencies

Standard library only: `time`, `random`, `functools`. Nothing else.
