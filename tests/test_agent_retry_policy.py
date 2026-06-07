"""Tests for agent-retry-policy.

These tests use only the Python standard-library ``unittest`` framework so
they can run with no third-party dependencies::

    python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

# Make the ``src`` layout package importable without installing it, so the
# suite runs with: python3 -m unittest discover -s tests
_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from agent_retry_policy import (
    AttemptResult,
    RetryExhausted,
    RetryPolicy,
    make_retry_policy,
)


# --- Test helpers ---------------------------------------------------------


class FakeSleep:
    """Records the delays it is asked to sleep for without blocking."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def no_sleep(seconds: float) -> None:
    """A sleep replacement that does nothing."""


def always_fail() -> None:
    raise ValueError("always fails")


def fail_n_times(n: int):
    """Return a callable that raises ``n`` times, then returns ``"ok"``."""
    calls = [0]

    def fn() -> str:
        calls[0] += 1
        if calls[0] <= n:
            raise ValueError(f"fail #{calls[0]}")
        return "ok"

    return fn


# --- Basic ----------------------------------------------------------------


class BasicTests(unittest.TestCase):
    def test_success_on_first_try(self):
        policy = RetryPolicy(max_attempts=3, sleep_fn=no_sleep)
        self.assertEqual(policy.execute(lambda: "hello"), "hello")

    def test_retry_and_succeed(self):
        fn = fail_n_times(2)
        policy = RetryPolicy(max_attempts=3, initial_wait=0, sleep_fn=no_sleep)
        self.assertEqual(policy.execute(fn), "ok")

    def test_exhausted_raises(self):
        policy = RetryPolicy(max_attempts=3, sleep_fn=no_sleep)
        with self.assertRaises(RetryExhausted) as ctx:
            policy.execute(always_fail)
        self.assertEqual(ctx.exception.attempts, 3)

    def test_exhausted_last_exception(self):
        policy = RetryPolicy(max_attempts=2, sleep_fn=no_sleep)
        with self.assertRaises(RetryExhausted) as ctx:
            policy.execute(always_fail)
        self.assertIsInstance(ctx.exception.last_exception, ValueError)

    def test_exhausted_str(self):
        exc = RetryExhausted(3, ValueError("bad"))
        self.assertIn("3", str(exc))

    def test_max_attempts_one(self):
        policy = RetryPolicy(max_attempts=1, sleep_fn=no_sleep)
        with self.assertRaises(RetryExhausted):
            policy.execute(always_fail)

    def test_only_one_call_when_max_attempts_one(self):
        calls = [0]

        def fn():
            calls[0] += 1
            raise ValueError("x")

        policy = RetryPolicy(max_attempts=1, sleep_fn=no_sleep)
        with self.assertRaises(RetryExhausted):
            policy.execute(fn)
        self.assertEqual(calls[0], 1)


# --- Backoff --------------------------------------------------------------


class BackoffTests(unittest.TestCase):
    def test_wait_seconds_first_attempt(self):
        policy = RetryPolicy(initial_wait=1.0, multiplier=2.0, jitter=False)
        self.assertEqual(policy.wait_seconds(0), 0.0)

    def test_wait_seconds_negative_attempt_is_zero(self):
        policy = RetryPolicy(initial_wait=1.0, multiplier=2.0, jitter=False)
        self.assertEqual(policy.wait_seconds(-5), 0.0)

    def test_wait_seconds_second_attempt(self):
        policy = RetryPolicy(initial_wait=1.0, multiplier=2.0, jitter=False)
        self.assertAlmostEqual(policy.wait_seconds(1), 1.0)

    def test_wait_seconds_third_attempt(self):
        policy = RetryPolicy(initial_wait=1.0, multiplier=2.0, jitter=False)
        self.assertAlmostEqual(policy.wait_seconds(2), 2.0)

    def test_wait_seconds_exponential_schedule(self):
        policy = RetryPolicy(initial_wait=1.0, multiplier=2.0, jitter=False)
        schedule = [policy.wait_seconds(i) for i in range(5)]
        self.assertEqual(schedule, [0.0, 1.0, 2.0, 4.0, 8.0])

    def test_wait_seconds_max_wait(self):
        policy = RetryPolicy(
            initial_wait=1.0, multiplier=10.0, max_wait=5.0, jitter=False
        )
        self.assertAlmostEqual(policy.wait_seconds(10), 5.0)

    def test_jitter_within_bounds(self):
        policy = RetryPolicy(initial_wait=10.0, multiplier=1.0, jitter=True)
        for _ in range(100):
            wait = policy.wait_seconds(1)
            # base wait is 10.0; jitter adds 0..25% of the base
            self.assertGreaterEqual(wait, 10.0)
            self.assertLessEqual(wait, 12.5)

    def test_jitter_adds_randomness(self):
        policy = RetryPolicy(initial_wait=10.0, multiplier=1.0, jitter=True)
        waits = {policy.wait_seconds(1) for _ in range(20)}
        self.assertGreater(len(waits), 1)  # not all identical

    def test_sleep_called_on_retry(self):
        fake = FakeSleep()
        policy = RetryPolicy(
            max_attempts=3, initial_wait=5.0, jitter=False, sleep_fn=fake
        )
        with self.assertRaises(RetryExhausted):
            policy.execute(always_fail)
        self.assertEqual(len(fake.calls), 2)  # waits before retries 1 and 2

    def test_no_sleep_on_first_attempt(self):
        fake = FakeSleep()
        policy = RetryPolicy(max_attempts=1, sleep_fn=fake)
        with self.assertRaises(RetryExhausted):
            policy.execute(always_fail)
        self.assertEqual(fake.calls, [])


# --- should_retry ---------------------------------------------------------


class ShouldRetryTests(unittest.TestCase):
    def test_should_retry_true(self):
        policy = RetryPolicy(max_attempts=3)
        self.assertTrue(policy.should_retry(0, ValueError("x")))

    def test_should_retry_last_attempt(self):
        policy = RetryPolicy(max_attempts=3)
        self.assertFalse(policy.should_retry(2, ValueError("x")))

    def test_should_retry_single_attempt(self):
        policy = RetryPolicy(max_attempts=1)
        self.assertFalse(policy.should_retry(0, ValueError("x")))

    def test_should_retry_non_matching_exception(self):
        policy = RetryPolicy(max_attempts=3, on_exceptions=(ValueError,))
        self.assertFalse(policy.should_retry(0, TypeError("x")))


# --- on_exceptions --------------------------------------------------------


class OnExceptionsTests(unittest.TestCase):
    def test_only_retry_on_matching_exception(self):
        policy = RetryPolicy(
            max_attempts=3, on_exceptions=(ValueError,), sleep_fn=no_sleep
        )

        def raise_type_error():
            raise TypeError("not retryable")

        with self.assertRaises(TypeError):
            policy.execute(raise_type_error)

    def test_non_matching_exception_not_retried(self):
        calls = [0]

        def fn():
            calls[0] += 1
            raise TypeError("nope")

        policy = RetryPolicy(
            max_attempts=5, on_exceptions=(ValueError,), sleep_fn=no_sleep
        )
        with self.assertRaises(TypeError):
            policy.execute(fn)
        self.assertEqual(calls[0], 1)  # raised immediately, no retries

    def test_retry_on_multiple_exception_types(self):
        calls = [0]

        def fn():
            calls[0] += 1
            if calls[0] == 1:
                raise ValueError("v")
            if calls[0] == 2:
                raise ConnectionError("c")
            return "ok"

        policy = RetryPolicy(
            max_attempts=3,
            on_exceptions=(ValueError, ConnectionError),
            sleep_fn=no_sleep,
        )
        self.assertEqual(policy.execute(fn), "ok")

    def test_base_exception_propagates_by_default(self):
        # KeyboardInterrupt is a BaseException but not an Exception, so the
        # default on_exceptions=(Exception,) must let it propagate untouched.
        policy = RetryPolicy(max_attempts=3, sleep_fn=no_sleep)

        def fn():
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            policy.execute(fn)


# --- on_attempt callback --------------------------------------------------


class OnAttemptTests(unittest.TestCase):
    def test_on_attempt_called(self):
        seen = []
        policy = RetryPolicy(
            max_attempts=3, sleep_fn=no_sleep, on_attempt=seen.append
        )
        with self.assertRaises(RetryExhausted):
            policy.execute(always_fail)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(isinstance(r, AttemptResult) for r in seen))

    def test_on_attempt_has_exception(self):
        seen = []
        policy = RetryPolicy(
            max_attempts=2, sleep_fn=no_sleep, on_attempt=seen.append
        )
        with self.assertRaises(RetryExhausted):
            policy.execute(always_fail)
        self.assertIsNotNone(seen[0].exception)

    def test_on_attempt_records_attempt_index(self):
        seen = []
        policy = RetryPolicy(
            max_attempts=3, sleep_fn=no_sleep, on_attempt=seen.append
        )
        with self.assertRaises(RetryExhausted):
            policy.execute(always_fail)
        self.assertEqual([r.attempt for r in seen], [0, 1, 2])
        self.assertTrue(all(r.success is False for r in seen))

    def test_on_attempt_not_called_on_success(self):
        seen = []
        policy = RetryPolicy(
            max_attempts=3, sleep_fn=no_sleep, on_attempt=seen.append
        )
        policy.execute(lambda: "ok")
        self.assertEqual(seen, [])


# --- decorator ------------------------------------------------------------


class DecoratorTests(unittest.TestCase):
    def test_retry_decorator_success(self):
        policy = RetryPolicy(max_attempts=3, sleep_fn=no_sleep)
        calls = [0]

        @policy.retry
        def fn():
            calls[0] += 1
            if calls[0] < 3:
                raise ValueError("not yet")
            return "done"

        self.assertEqual(fn(), "done")
        self.assertEqual(calls[0], 3)

    def test_retry_decorator_exhausted(self):
        policy = RetryPolicy(max_attempts=2, sleep_fn=no_sleep)

        @policy.retry
        def fn():
            raise ValueError("fail")

        with self.assertRaises(RetryExhausted):
            fn()

    def test_retry_decorator_preserves_name(self):
        policy = RetryPolicy()

        @policy.retry
        def my_func():
            return 1

        self.assertEqual(my_func.__name__, "my_func")

    def test_retry_decorator_passes_args(self):
        policy = RetryPolicy(sleep_fn=no_sleep)

        @policy.retry
        def add(a, b):
            return a + b

        self.assertEqual(add(2, 3), 5)


# --- validation -----------------------------------------------------------


class ValidationTests(unittest.TestCase):
    def test_max_attempts_zero_raises(self):
        with self.assertRaises(ValueError):
            RetryPolicy(max_attempts=0)

    def test_initial_wait_negative_raises(self):
        with self.assertRaises(ValueError):
            RetryPolicy(initial_wait=-1)

    def test_multiplier_less_than_one_raises(self):
        with self.assertRaises(ValueError):
            RetryPolicy(multiplier=0.5)


# --- make_retry_policy ----------------------------------------------------


class MakeRetryPolicyTests(unittest.TestCase):
    def test_make_retry_policy(self):
        p = make_retry_policy(max_attempts=5, initial_wait=2.0)
        self.assertEqual(p.max_attempts, 5)
        self.assertEqual(p.initial_wait, 2.0)

    def test_make_retry_policy_returns_policy(self):
        self.assertIsInstance(make_retry_policy(), RetryPolicy)

    def test_make_retry_policy_forwards_sleep_fn(self):
        fake = FakeSleep()
        p = make_retry_policy(
            max_attempts=2, initial_wait=3.0, jitter=False, sleep_fn=fake
        )
        with self.assertRaises(RetryExhausted):
            p.execute(always_fail)
        self.assertEqual(fake.calls, [3.0])

    def test_make_retry_policy_forwards_on_attempt(self):
        seen = []
        p = make_retry_policy(
            max_attempts=2, sleep_fn=no_sleep, on_attempt=seen.append
        )
        with self.assertRaises(RetryExhausted):
            p.execute(always_fail)
        self.assertEqual(len(seen), 2)


# --- repr -----------------------------------------------------------------


class ReprTests(unittest.TestCase):
    def test_repr(self):
        p = RetryPolicy(max_attempts=3)
        self.assertIn("RetryPolicy", repr(p))

    def test_repr_includes_settings(self):
        p = RetryPolicy(max_attempts=4, initial_wait=2.0, multiplier=3.0)
        text = repr(p)
        self.assertIn("max_attempts=4", text)
        self.assertIn("multiplier=3.0", text)


# --- execute argument passing ---------------------------------------------


class ExecuteArgsTests(unittest.TestCase):
    def test_execute_returns_fn_result(self):
        policy = RetryPolicy(sleep_fn=no_sleep)
        self.assertEqual(policy.execute(lambda: {"k": "v"}), {"k": "v"})

    def test_execute_passes_args(self):
        policy = RetryPolicy(sleep_fn=no_sleep)
        self.assertEqual(policy.execute(lambda x, y: x + y, 3, 4), 7)

    def test_execute_passes_kwargs(self):
        policy = RetryPolicy(sleep_fn=no_sleep)
        self.assertEqual(policy.execute(lambda x, y=0: x + y, 10, y=5), 15)


if __name__ == "__main__":
    unittest.main()
