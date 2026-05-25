"""Retry policy objects for LLM agent error handling.

Define reusable retry strategies with exponential backoff and optional jitter,
then drive them through a stateful :class:`RetryState`.

Example::

    from agent_retry_policy import RetryPolicy, RetryState

    policy = RetryPolicy(max_attempts=4, base_delay=1.0, backoff_factor=2.0)
    state = RetryState(policy)

    for attempt in range(policy.max_attempts):
        try:
            result = call_llm()
            break
        except Exception:
            if not state.next():
                raise
            time.sleep(state.delay())

    # Or use factory helpers:
    policy = RetryPolicy.no_retry()        # fail immediately
    policy = RetryPolicy.linear(3, 2.0)   # 3 attempts, constant 2s delay
    policy = RetryPolicy.exponential(5)    # 5 attempts, doubling delay
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass
class RetryPolicy:
    """Configuration for a retry strategy.

    Delays are computed as::

        delay = min(base_delay * (backoff_factor ** attempt), max_delay)

    If *jitter* is ``True``, a random fraction in ``[0, delay]`` is added
    so concurrent retriers do not pile up at the same interval.

    Attributes:
        max_attempts:   Maximum number of total attempts (including the first).
        base_delay:     Delay (seconds) before the first retry.
        max_delay:      Upper bound on computed delay.
        backoff_factor: Multiplier applied per retry.
        jitter:         Add random jitter to computed delay.
    """

    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    backoff_factor: float = 2.0
    jitter: bool = True

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @classmethod
    def no_retry(cls) -> RetryPolicy:
        """Return a policy that never retries (only one attempt)."""
        return cls(max_attempts=1, base_delay=0.0, jitter=False)

    @classmethod
    def linear(
        cls,
        max_attempts: int = 3,
        delay: float = 1.0,
        *,
        jitter: bool = False,
    ) -> RetryPolicy:
        """Return a policy with constant delay between retries.

        Args:
            max_attempts: Total attempts including first.
            delay:        Fixed wait between attempts.
            jitter:       Whether to add jitter.
        """
        return cls(
            max_attempts=max_attempts,
            base_delay=delay,
            max_delay=delay,
            backoff_factor=1.0,
            jitter=jitter,
        )

    @classmethod
    def exponential(
        cls,
        max_attempts: int = 5,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        backoff_factor: float = 2.0,
        *,
        jitter: bool = True,
    ) -> RetryPolicy:
        """Return an exponential backoff policy.

        Args:
            max_attempts:   Total attempts.
            base_delay:     Initial delay in seconds.
            max_delay:      Ceiling on delay.
            backoff_factor: Multiplier per retry.
            jitter:         Whether to add jitter.
        """
        return cls(
            max_attempts=max_attempts,
            base_delay=base_delay,
            max_delay=max_delay,
            backoff_factor=backoff_factor,
            jitter=jitter,
        )

    # ------------------------------------------------------------------
    # Delay computation
    # ------------------------------------------------------------------

    def delay_for(self, attempt: int, *, _rng: random.Random | None = None) -> float:
        """Compute the delay (seconds) before retry number *attempt*.

        *attempt* is 1-based: 1 = delay before second try, 2 = before third, etc.

        Args:
            attempt: Retry number (1 = first retry).
            _rng:    Optional seeded :class:`random.Random` for deterministic tests.

        Returns:
            Delay in seconds (may be 0.0 when ``base_delay`` is 0).
        """
        raw = self.base_delay * (self.backoff_factor ** (attempt - 1))
        capped = min(raw, self.max_delay)
        if self.jitter and capped > 0:
            rng = _rng or random
            capped += rng.uniform(0, capped)
            capped = min(capped, self.max_delay * 2)
        return max(0.0, capped)

    def should_retry(self, attempt: int) -> bool:
        """``True`` if there are retries remaining after *attempt* total tries.

        Args:
            attempt: Number of attempts completed so far (1-indexed).
        """
        return attempt < self.max_attempts

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return policy as a plain dict."""
        return {
            "max_attempts": self.max_attempts,
            "base_delay": self.base_delay,
            "max_delay": self.max_delay,
            "backoff_factor": self.backoff_factor,
            "jitter": self.jitter,
        }


class RetryState:
    """Stateful driver for a :class:`RetryPolicy`.

    Track which attempt you are on and whether retries remain.

    Example::

        state = RetryState(RetryPolicy(max_attempts=3))
        # attempt 1 is free — just run the call
        while True:
            try:
                result = call()
                break
            except Exception:
                if not state.next():
                    raise
                time.sleep(state.delay())
    """

    def __init__(
        self,
        policy: RetryPolicy,
        *,
        _rng: random.Random | None = None,
    ) -> None:
        """
        Args:
            policy: The retry policy to follow.
            _rng:   Optional seeded RNG for deterministic tests.
        """
        self._policy = policy
        self._rng = _rng
        self._attempt: int = 0  # number of attempts completed so far

    # ------------------------------------------------------------------
    # Drive
    # ------------------------------------------------------------------

    def next(self) -> bool:
        """Advance past the current failed attempt.

        Returns:
            ``True`` if a retry is available (you should retry).
            ``False`` if the policy is exhausted (you should give up).
        """
        self._attempt += 1
        return self._policy.should_retry(self._attempt)

    def delay(self) -> float:
        """Return the recommended delay before the next attempt.

        Call this *after* :meth:`next` returns ``True``.
        """
        return self._policy.delay_for(self._attempt, _rng=self._rng)

    def reset(self) -> None:
        """Reset attempt counter to zero."""
        self._attempt = 0

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    @property
    def attempt(self) -> int:
        """Number of failed attempts recorded so far."""
        return self._attempt

    @property
    def policy(self) -> RetryPolicy:
        """The underlying :class:`RetryPolicy`."""
        return self._policy

    def remaining(self) -> int:
        """How many retries remain (0 means exhausted)."""
        return max(0, self._policy.max_attempts - self._attempt - 1)

    def is_exhausted(self) -> bool:
        """``True`` if no more retries are available."""
        return self._attempt >= self._policy.max_attempts

    def __repr__(self) -> str:
        return (
            f"RetryState(attempt={self._attempt}, "
            f"max={self._policy.max_attempts}, "
            f"remaining={self.remaining()})"
        )
