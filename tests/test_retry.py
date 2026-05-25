"""Tests for agent_retry_policy.RetryPolicy."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agent_retry_policy import RetryExhaustedError, RetryPolicy  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_fn(fail_n_times: int, *, exc_type: type = ValueError, result="ok"):
    """Return a callable that fails fail_n_times then returns result."""
    calls = []

    def fn():
        calls.append(1)
        if len(calls) <= fail_n_times:
            raise exc_type(f"fail #{len(calls)}")
        return result

    return fn


async def make_async_fn(fail_n_times: int, *, exc_type: type = ValueError, result="ok"):
    """Async version of make_fn — returns a coroutine function."""

    calls = []

    async def fn():
        calls.append(1)
        if len(calls) <= fail_n_times:
            raise exc_type(f"async fail #{len(calls)}")
        return result

    return fn


# ---------------------------------------------------------------------------
# Basic sync execute() behaviour
# ---------------------------------------------------------------------------


class TestExecuteSuccess:
    def test_succeeds_first_try_returns_result(self):
        policy = RetryPolicy()
        fn = make_fn(0, result="hello")
        assert policy.execute(fn) == "hello"

    def test_attempt_count_is_1_on_first_try_success(self):
        policy = RetryPolicy()
        policy.execute(make_fn(0))
        assert policy.attempt_count == 1

    def test_fails_then_succeeds_returns_result(self):
        policy = RetryPolicy(max_retries=3)
        fn = make_fn(2, result="done")
        with patch("time.sleep"):
            assert policy.execute(fn) == "done"

    def test_fails_then_succeeds_attempt_count(self):
        policy = RetryPolicy(max_retries=3)
        fn = make_fn(2)
        with patch("time.sleep"):
            policy.execute(fn)
        assert policy.attempt_count == 3  # 2 failures + 1 success


class TestExecuteExhausted:
    def test_always_fails_raises_retry_exhausted(self):
        policy = RetryPolicy(max_retries=2)
        fn = make_fn(99)
        with patch("time.sleep"):
            with pytest.raises(RetryExhaustedError):
                policy.execute(fn)

    def test_exhausted_attempts_field(self):
        policy = RetryPolicy(max_retries=2)
        fn = make_fn(99)
        with patch("time.sleep"):
            with pytest.raises(RetryExhaustedError) as exc_info:
                policy.execute(fn)
        # 1 initial + 2 retries = 3 attempts
        assert exc_info.value.attempts == 3

    def test_exhausted_last_exc_is_last_raised(self):
        policy = RetryPolicy(max_retries=1)
        fn = make_fn(99, exc_type=RuntimeError)
        with patch("time.sleep"):
            with pytest.raises(RetryExhaustedError) as exc_info:
                policy.execute(fn)
        assert isinstance(exc_info.value.last_exc, RuntimeError)

    def test_attempt_count_equals_max_retries_plus_one_on_exhaust(self):
        policy = RetryPolicy(max_retries=3)
        fn = make_fn(99)
        with patch("time.sleep"):
            with pytest.raises(RetryExhaustedError):
                policy.execute(fn)
        assert policy.attempt_count == 4


class TestNeverPolicy:
    def test_never_raises_immediately_on_failure(self):
        policy = RetryPolicy.never()
        fn = make_fn(99)
        with pytest.raises(RetryExhaustedError) as exc_info:
            policy.execute(fn)
        assert exc_info.value.attempts == 1

    def test_never_attempt_count_is_1(self):
        policy = RetryPolicy.never()
        fn = make_fn(99)
        with pytest.raises(RetryExhaustedError):
            policy.execute(fn)
        assert policy.attempt_count == 1


# ---------------------------------------------------------------------------
# retry_on filtering
# ---------------------------------------------------------------------------


class TestRetryOn:
    def test_retry_on_listed_exception_retries(self):
        policy = RetryPolicy(max_retries=2, retry_on=[ValueError])
        fn = make_fn(1, exc_type=ValueError, result="good")
        with patch("time.sleep"):
            assert policy.execute(fn) == "good"

    def test_retry_on_non_listed_exception_reraises_immediately(self):
        policy = RetryPolicy(max_retries=5, retry_on=[ValueError])
        fn = make_fn(99, exc_type=TypeError)
        with pytest.raises(TypeError):
            policy.execute(fn)
        # Only 1 attempt made — didn't exhaust
        assert policy.attempt_count == 1

    def test_retry_on_none_retries_any_exception(self):
        policy = RetryPolicy(max_retries=2, retry_on=None)
        fn = make_fn(1, exc_type=KeyError, result="any")
        with patch("time.sleep"):
            assert policy.execute(fn) == "any"

    def test_retry_on_multiple_types(self):
        policy = RetryPolicy(max_retries=3, retry_on=[ValueError, RuntimeError])
        fn = make_fn(2, exc_type=RuntimeError, result="multi")
        with patch("time.sleep"):
            assert policy.execute(fn) == "multi"


# ---------------------------------------------------------------------------
# on_retry callback
# ---------------------------------------------------------------------------


class TestOnRetryCallback:
    def test_on_retry_called_with_attempt_and_exc(self):
        callback = MagicMock()
        policy = RetryPolicy(max_retries=2, on_retry=callback, wait_seconds=0)
        fn = make_fn(2, result="cb")
        with patch("time.sleep"):
            policy.execute(fn)
        assert callback.call_count == 2
        first_call_args = callback.call_args_list[0]
        assert first_call_args[0][0] == 1  # attempt=1
        assert isinstance(first_call_args[0][1], ValueError)

    def test_on_retry_not_called_on_first_try_success(self):
        callback = MagicMock()
        policy = RetryPolicy(max_retries=3, on_retry=callback)
        policy.execute(make_fn(0))
        callback.assert_not_called()

    def test_on_retry_attempt_increments_correctly(self):
        seen = []
        policy = RetryPolicy(
            max_retries=3,
            on_retry=lambda attempt, exc: seen.append(attempt),
            wait_seconds=0,
        )
        fn = make_fn(3, result="inc")
        with patch("time.sleep"):
            policy.execute(fn)
        assert seen == [1, 2, 3]


# ---------------------------------------------------------------------------
# Backoff / sleep timing
# ---------------------------------------------------------------------------


class TestBackoff:
    def test_sleep_called_with_increasing_duration(self):
        policy = RetryPolicy(max_retries=3, wait_seconds=1.0, backoff=2.0)
        fn = make_fn(3, result="backoff")
        with patch("time.sleep") as mock_sleep:
            policy.execute(fn)
        # Retry 1: 1.0 * 2**0 = 1.0
        # Retry 2: 1.0 * 2**1 = 2.0
        # Retry 3: 1.0 * 2**2 = 4.0
        durations = [c[0][0] for c in mock_sleep.call_args_list]
        assert durations == [1.0, 2.0, 4.0]

    def test_no_sleep_when_max_retries_zero(self):
        policy = RetryPolicy.never()
        fn = make_fn(99)
        with patch("time.sleep") as mock_sleep:
            with pytest.raises(RetryExhaustedError):
                policy.execute(fn)
        mock_sleep.assert_not_called()


# ---------------------------------------------------------------------------
# Async execute
# ---------------------------------------------------------------------------


async def _noop_sleep(_):
    """Async no-op replacement for asyncio.sleep."""


class TestExecuteAsync:
    @pytest.mark.asyncio
    async def test_async_fn_succeeds_returns_result(self):
        policy = RetryPolicy(max_retries=2)
        fn = await make_async_fn(0, result="async_ok")
        with patch("asyncio.sleep", side_effect=_noop_sleep):
            result = await policy.execute_async(fn)
        assert result == "async_ok"

    @pytest.mark.asyncio
    async def test_async_fn_retried_on_failure(self):
        policy = RetryPolicy(max_retries=3)
        fn = await make_async_fn(2, result="retried")
        with patch("asyncio.sleep", side_effect=_noop_sleep):
            result = await policy.execute_async(fn)
        assert result == "retried"
        assert policy.attempt_count == 3

    @pytest.mark.asyncio
    async def test_async_fn_exhausted_raises(self):
        policy = RetryPolicy(max_retries=1)
        fn = await make_async_fn(99)
        with patch("asyncio.sleep", side_effect=_noop_sleep):
            with pytest.raises(RetryExhaustedError) as exc_info:
                await policy.execute_async(fn)
        assert exc_info.value.attempts == 2


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------


class TestRetryDecorator:
    def test_retry_decorator_wraps_sync_fn(self):
        policy = RetryPolicy(max_retries=2)

        call_count = []

        @policy.retry
        def step():
            call_count.append(1)
            if len(call_count) < 2:
                raise ValueError("not yet")
            return "decorated"

        with patch("time.sleep"):
            result = step()
        assert result == "decorated"
        assert len(call_count) == 2

    @pytest.mark.asyncio
    async def test_retry_async_decorator_wraps_async_fn(self):
        policy = RetryPolicy(max_retries=2)

        call_count = []

        @policy.retry_async
        async def async_step():
            call_count.append(1)
            if len(call_count) < 3:
                raise ValueError("not yet")
            return "async_decorated"

        with patch("asyncio.sleep", side_effect=_noop_sleep):
            result = await async_step()
        assert result == "async_decorated"
        assert len(call_count) == 3


# ---------------------------------------------------------------------------
# Reusability and misc
# ---------------------------------------------------------------------------


class TestReusability:
    def test_policy_reusable_across_multiple_calls(self):
        policy = RetryPolicy(max_retries=2)
        with patch("time.sleep"):
            for i in range(3):
                fn = make_fn(1, result=f"run_{i}")
                result = policy.execute(fn)
                assert result == f"run_{i}"
                assert policy.attempt_count == 2  # 1 fail + 1 success each time

    def test_attempt_count_reset_between_calls(self):
        policy = RetryPolicy(max_retries=1)
        with patch("time.sleep"):
            policy.execute(make_fn(1, result="a"))
        assert policy.attempt_count == 2

        policy.execute(make_fn(0, result="b"))
        assert policy.attempt_count == 1  # fresh count for second call


class TestForeverPolicy:
    def test_forever_has_large_max_retries(self):
        policy = RetryPolicy.forever()
        assert policy.max_retries >= 999


class TestRetryExhaustedError:
    def test_error_str_contains_attempts(self):
        exc = RetryExhaustedError(5, ValueError("boom"))
        assert "5" in str(exc)

    def test_error_str_contains_last_exc(self):
        exc = RetryExhaustedError(3, ValueError("root cause"))
        assert "root cause" in str(exc)
