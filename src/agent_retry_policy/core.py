"""Configurable retry policy with exponential backoff for LLM API calls.

Zero dependencies — uses time, random from the standard library.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, Type


class RetryExhausted(Exception):
    """Raised when all retry attempts have been exhausted."""
    def __init__(self, attempts: int, last_exception: BaseException) -> None:
        self.attempts = attempts
        self.last_exception = last_exception
        super().__init__(f"all {attempts} attempts failed: {last_exception}")


@dataclass
class AttemptResult:
    """Info about a single attempt."""
    attempt: int
    exception: BaseException | None
    wait_seconds: float
    success: bool


class RetryPolicy:
    """Configurable retry policy with exponential backoff and optional jitter.

    Example::

        policy = RetryPolicy(max_attempts=3, initial_wait=1.0, multiplier=2.0)

        result = policy.execute(client.messages.create, model=..., messages=...)
    """

    def __init__(
        self,
        max_attempts: int = 3,
        *,
        initial_wait: float = 1.0,
        max_wait: float = 60.0,
        multiplier: float = 2.0,
        jitter: bool = True,
        on_exceptions: tuple[Type[BaseException], ...] = (Exception,),
        on_attempt: Callable[[AttemptResult], None] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        """
        Args:
            max_attempts: total number of attempts (including the first).
            initial_wait: seconds to wait before the second attempt.
            max_wait: maximum wait in seconds.
            multiplier: backoff multiplier per attempt.
            jitter: if True, add random jitter (0 to wait * 0.25).
            on_exceptions: exception types to retry on; others propagate immediately.
            on_attempt: optional callback receiving AttemptResult after each failed attempt.
            sleep_fn: override time.sleep (useful for testing).
        """
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if initial_wait < 0:
            raise ValueError("initial_wait must be >= 0")
        if multiplier < 1:
            raise ValueError("multiplier must be >= 1")
        self.max_attempts = max_attempts
        self.initial_wait = initial_wait
        self.max_wait = max_wait
        self.multiplier = multiplier
        self.jitter = jitter
        self.on_exceptions = on_exceptions
        self._on_attempt = on_attempt
        self._sleep = sleep_fn or time.sleep

    def wait_seconds(self, attempt: int) -> float:
        """Compute wait before attempt N (0-indexed).

        Attempt 0 = first try (no wait).
        Attempt 1 = first retry (wait initial_wait).
        """
        if attempt <= 0:
            return 0.0
        wait = self.initial_wait * (self.multiplier ** (attempt - 1))
        wait = min(wait, self.max_wait)
        if self.jitter:
            wait += random.uniform(0, wait * 0.25)
        return wait

    def should_retry(self, attempt: int, exception: BaseException) -> bool:
        """Return True if we should retry after this exception on this attempt number."""
        if attempt >= self.max_attempts - 1:
            return False
        return isinstance(exception, self.on_exceptions)

    def execute(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute fn with retries.

        Args:
            fn: the callable to execute.
            *args, **kwargs: passed to fn.

        Returns:
            The return value of fn on success.

        Raises:
            RetryExhausted: if all attempts fail.
            Exception: immediately, if not in on_exceptions.
        """
        last_exc: BaseException | None = None
        for attempt in range(self.max_attempts):
            wait = self.wait_seconds(attempt)
            if wait > 0:
                self._sleep(wait)
            try:
                return fn(*args, **kwargs)
            except BaseException as exc:
                last_exc = exc
                result = AttemptResult(
                    attempt=attempt,
                    exception=exc,
                    wait_seconds=wait,
                    success=False,
                )
                if self._on_attempt:
                    self._on_attempt(result)
                if not isinstance(exc, self.on_exceptions):
                    raise
                if not self.should_retry(attempt, exc):
                    break
        raise RetryExhausted(self.max_attempts, last_exc)  # type: ignore[arg-type]

    def retry(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Decorator: wrap a function with this retry policy."""
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return self.execute(fn, *args, **kwargs)
        return wrapper

    def __repr__(self) -> str:
        return (
            f"RetryPolicy(max_attempts={self.max_attempts}, "
            f"initial_wait={self.initial_wait}, multiplier={self.multiplier})"
        )


def make_retry_policy(
    max_attempts: int = 3,
    *,
    initial_wait: float = 1.0,
    max_wait: float = 60.0,
    multiplier: float = 2.0,
    jitter: bool = True,
    on_exceptions: tuple[Type[BaseException], ...] = (Exception,),
    on_attempt: Callable[[AttemptResult], None] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> RetryPolicy:
    """Convenience constructor for a :class:`RetryPolicy`.

    Accepts the same arguments as :class:`RetryPolicy` and returns a
    configured instance. Useful when you prefer a function call to a
    constructor, or want a single import for building policies.

    Args:
        max_attempts: total number of attempts (including the first).
        initial_wait: seconds to wait before the second attempt.
        max_wait: maximum wait in seconds.
        multiplier: backoff multiplier per attempt.
        jitter: if True, add random jitter (0 to wait * 0.25).
        on_exceptions: exception types to retry on; others propagate immediately.
        on_attempt: optional callback receiving AttemptResult after each failed attempt.
        sleep_fn: override time.sleep (useful for testing).

    Returns:
        A configured :class:`RetryPolicy` instance.
    """
    return RetryPolicy(
        max_attempts=max_attempts,
        initial_wait=initial_wait,
        max_wait=max_wait,
        multiplier=multiplier,
        jitter=jitter,
        on_exceptions=on_exceptions,
        on_attempt=on_attempt,
        sleep_fn=sleep_fn,
    )
