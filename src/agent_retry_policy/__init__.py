"""General-purpose retry policy for agent steps and callables."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from functools import wraps


class RetryExhaustedError(Exception):
    """Raised when all retry attempts are exhausted."""

    def __init__(self, attempts: int, last_exc: Exception) -> None:
        self.attempts = attempts
        self.last_exc = last_exc
        super().__init__(f"Retry exhausted after {attempts} attempts: {last_exc}")


class RetryPolicy:
    """Define and apply a retry policy to any callable."""

    def __init__(
        self,
        max_retries: int = 3,
        wait_seconds: float = 1.0,
        backoff: float = 1.5,
        retry_on: list[type] | None = None,
        on_retry: Callable | None = None,
    ) -> None:
        """
        Args:
            max_retries:   Maximum number of retry attempts after the first try.
                           Total attempts = max_retries + 1.
            wait_seconds:  Base wait time before the first retry.
            backoff:       Multiplier applied per retry:
                           wait = wait_seconds * (backoff ** (N-1))
                           where N = 1 for the first retry, 2 for second, etc.
            retry_on:      Exception types to catch and retry.
                           None means retry on any Exception.
            on_retry:      Callable invoked *before* waiting on each retry.
                           Signature: on_retry(attempt: int, exc: Exception)
                           attempt=1 on first retry, 2 on second, etc.
        """
        self.max_retries = max_retries
        self.wait_seconds = wait_seconds
        self.backoff = backoff
        self.retry_on = retry_on
        self.on_retry = on_retry
        self._attempt_count: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _should_retry(self, exc: Exception) -> bool:
        if self.retry_on is None:
            return True
        return isinstance(exc, tuple(self.retry_on))

    def _wait_for(self, attempt: int) -> float:
        """Return sleep duration for retry attempt N (1-indexed)."""
        return self.wait_seconds * (self.backoff ** (attempt - 1))

    # ------------------------------------------------------------------
    # Sync execute
    # ------------------------------------------------------------------

    def execute(self, fn: Callable, *args, **kwargs):
        """Call fn(*args, **kwargs) with retry logic.

        Raises:
            RetryExhaustedError: if all attempts fail.
            Exception: immediately re-raised if the exception type is not in retry_on.
        """
        self._attempt_count = 0
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self._attempt_count += 1
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if not self._should_retry(exc):
                    raise
                retry_num = attempt + 1  # 1-indexed retry counter
                if attempt < self.max_retries:
                    if self.on_retry is not None:
                        self.on_retry(retry_num, exc)
                    time.sleep(self._wait_for(retry_num))

        raise RetryExhaustedError(self._attempt_count, last_exc)

    # ------------------------------------------------------------------
    # Async execute
    # ------------------------------------------------------------------

    async def execute_async(self, fn: Callable, *args, **kwargs):
        """Async version of execute(); uses asyncio.sleep for waits."""
        self._attempt_count = 0
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self._attempt_count += 1
            try:
                return await fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if not self._should_retry(exc):
                    raise
                retry_num = attempt + 1
                if attempt < self.max_retries:
                    if self.on_retry is not None:
                        self.on_retry(retry_num, exc)
                    await asyncio.sleep(self._wait_for(retry_num))

        raise RetryExhaustedError(self._attempt_count, last_exc)

    # ------------------------------------------------------------------
    # Decorators
    # ------------------------------------------------------------------

    def retry(self, fn: Callable) -> Callable:
        """Decorator that wraps a sync callable with this retry policy."""

        @wraps(fn)
        def wrapper(*args, **kwargs):
            return self.execute(fn, *args, **kwargs)

        return wrapper

    def retry_async(self, fn: Callable) -> Callable:
        """Decorator that wraps an async callable with this retry policy."""

        @wraps(fn)
        async def wrapper(*args, **kwargs):
            return await self.execute_async(fn, *args, **kwargs)

        return wrapper

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def attempt_count(self) -> int:
        """Number of attempts made in the most recent execute() call."""
        return self._attempt_count

    # ------------------------------------------------------------------
    # Factory class methods
    # ------------------------------------------------------------------

    @classmethod
    def never(cls) -> RetryPolicy:
        """Return a policy that raises immediately on the first failure (no retries)."""
        return cls(max_retries=0)

    @classmethod
    def forever(cls, wait_seconds: float = 1.0) -> RetryPolicy:
        """Return a policy with a very large retry count (practically infinite)."""
        return cls(max_retries=999, wait_seconds=wait_seconds)


__all__ = [
    "RetryExhaustedError",
    "RetryPolicy",
]
