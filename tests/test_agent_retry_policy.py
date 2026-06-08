"""Tests for agent-retry-policy."""

import pytest
from agent_retry_policy import (
    AttemptResult,
    RetryExhausted,
    RetryPolicy,
    make_retry_policy,
)


# Fake sleep that records delays without blocking
class FakeSleep:
    def __init__(self):
        self.calls = []

    def __call__(self, seconds):
        self.calls.append(seconds)


def no_sleep(s):
    pass


def always_fail():
    raise ValueError("always fails")


def fail_n_times(n):
    calls = [0]

    def fn():
        calls[0] += 1
        if calls[0] <= n:
            raise ValueError(f"fail #{calls[0]}")
        return "ok"

    return fn


# --- Basic ---


def test_success_on_first_try():
    policy = RetryPolicy(max_attempts=3, sleep_fn=no_sleep)
    result = policy.execute(lambda: "hello")
    assert result == "hello"


def test_retry_and_succeed():
    fn = fail_n_times(2)
    policy = RetryPolicy(max_attempts=3, initial_wait=0, sleep_fn=no_sleep)
    result = policy.execute(fn)
    assert result == "ok"


def test_exhausted_raises():
    policy = RetryPolicy(max_attempts=3, sleep_fn=no_sleep)
    with pytest.raises(RetryExhausted) as exc_info:
        policy.execute(always_fail)
    assert exc_info.value.attempts == 3


def test_exhausted_last_exception():
    policy = RetryPolicy(max_attempts=2, sleep_fn=no_sleep)
    try:
        policy.execute(always_fail)
    except RetryExhausted as e:
        assert isinstance(e.last_exception, ValueError)


def test_exhausted_str():
    exc = RetryExhausted(3, ValueError("bad"))
    assert "3" in str(exc)


def test_max_attempts_one():
    policy = RetryPolicy(max_attempts=1, sleep_fn=no_sleep)
    with pytest.raises(RetryExhausted):
        policy.execute(always_fail)


# --- Backoff ---


def test_wait_seconds_first_attempt():
    policy = RetryPolicy(initial_wait=1.0, multiplier=2.0, jitter=False)
    assert policy.wait_seconds(0) == 0.0


def test_wait_seconds_second_attempt():
    policy = RetryPolicy(initial_wait=1.0, multiplier=2.0, jitter=False)
    assert policy.wait_seconds(1) == pytest.approx(1.0)


def test_wait_seconds_third_attempt():
    policy = RetryPolicy(initial_wait=1.0, multiplier=2.0, jitter=False)
    assert policy.wait_seconds(2) == pytest.approx(2.0)


def test_wait_seconds_max_wait():
    policy = RetryPolicy(initial_wait=1.0, multiplier=10.0, max_wait=5.0, jitter=False)
    assert policy.wait_seconds(10) == pytest.approx(5.0)


def test_jitter_adds_randomness():
    policy = RetryPolicy(initial_wait=10.0, multiplier=1.0, jitter=True)
    waits = {policy.wait_seconds(1) for _ in range(20)}
    assert len(waits) > 1  # not all the same


def test_jitter_never_exceeds_max_wait():
    policy = RetryPolicy(initial_wait=1.0, multiplier=10.0, max_wait=5.0, jitter=True)
    for _ in range(100):
        assert policy.wait_seconds(10) <= 5.0


def test_sleep_called_on_retry():
    fake = FakeSleep()
    policy = RetryPolicy(max_attempts=3, initial_wait=5.0, jitter=False, sleep_fn=fake)
    try:
        policy.execute(always_fail)
    except RetryExhausted:
        pass
    assert len(fake.calls) == 2  # retries 1 and 2


def test_no_sleep_on_first_attempt():
    fake = FakeSleep()
    policy = RetryPolicy(max_attempts=1, sleep_fn=fake)
    try:
        policy.execute(always_fail)
    except RetryExhausted:
        pass
    assert fake.calls == []


# --- should_retry ---


def test_should_retry_true():
    policy = RetryPolicy(max_attempts=3)
    assert policy.should_retry(0, ValueError("x")) is True


def test_should_retry_last_attempt():
    policy = RetryPolicy(max_attempts=3)
    assert policy.should_retry(2, ValueError("x")) is False


def test_should_retry_single_attempt():
    policy = RetryPolicy(max_attempts=1)
    assert policy.should_retry(0, ValueError("x")) is False


# --- on_exceptions ---


def test_only_retry_on_matching_exception():
    policy = RetryPolicy(max_attempts=3, on_exceptions=(ValueError,), sleep_fn=no_sleep)

    def raise_type_error():
        raise TypeError("not retryable")

    with pytest.raises(TypeError):
        policy.execute(raise_type_error)


def test_retry_on_multiple_exception_types():
    calls = [0]

    def fn():
        calls[0] += 1
        if calls[0] == 1:
            raise ValueError("v")
        if calls[0] == 2:
            raise ConnectionError("c")
        return "ok"

    policy = RetryPolicy(
        max_attempts=3, on_exceptions=(ValueError, ConnectionError), sleep_fn=no_sleep
    )
    result = policy.execute(fn)
    assert result == "ok"


# --- on_attempt callback ---


def test_on_attempt_called():
    seen = []

    def callback(r):
        seen.append(r)

    policy = RetryPolicy(max_attempts=3, sleep_fn=no_sleep, on_attempt=callback)
    try:
        policy.execute(always_fail)
    except RetryExhausted:
        pass
    assert len(seen) == 3
    assert all(isinstance(r, AttemptResult) for r in seen)


def test_on_attempt_has_exception():
    seen = []
    policy = RetryPolicy(
        max_attempts=2, sleep_fn=no_sleep, on_attempt=lambda r: seen.append(r)
    )
    try:
        policy.execute(always_fail)
    except RetryExhausted:
        pass
    assert seen[0].exception is not None


# --- decorator ---


def test_retry_decorator_success():
    policy = RetryPolicy(max_attempts=3, sleep_fn=no_sleep)
    calls = [0]

    @policy.retry
    def fn():
        calls[0] += 1
        if calls[0] < 3:
            raise ValueError("not yet")
        return "done"

    assert fn() == "done"
    assert calls[0] == 3


def test_retry_decorator_exhausted():
    policy = RetryPolicy(max_attempts=2, sleep_fn=no_sleep)

    @policy.retry
    def fn():
        raise ValueError("fail")

    with pytest.raises(RetryExhausted):
        fn()


def test_retry_decorator_preserves_name():
    policy = RetryPolicy()

    @policy.retry
    def my_func():
        return 1

    assert my_func.__name__ == "my_func"


# --- validation ---


def test_max_attempts_zero_raises():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


def test_initial_wait_negative_raises():
    with pytest.raises(ValueError):
        RetryPolicy(initial_wait=-1)


def test_multiplier_less_than_one_raises():
    with pytest.raises(ValueError):
        RetryPolicy(multiplier=0.5)


# --- make_retry_policy ---


def test_make_retry_policy():
    p = make_retry_policy(max_attempts=5, initial_wait=2.0)
    assert p.max_attempts == 5
    assert p.initial_wait == 2.0


# --- repr ---


def test_repr():
    p = RetryPolicy(max_attempts=3)
    assert "RetryPolicy" in repr(p)


# --- execute passes return value ---


def test_execute_returns_fn_result():
    policy = RetryPolicy(sleep_fn=no_sleep)
    result = policy.execute(lambda: {"key": "value"})
    assert result == {"key": "value"}


def test_execute_passes_args():
    policy = RetryPolicy(sleep_fn=no_sleep)
    result = policy.execute(lambda x, y: x + y, 3, 4)
    assert result == 7


def test_execute_passes_kwargs():
    policy = RetryPolicy(sleep_fn=no_sleep)
    result = policy.execute(lambda x, y=0: x + y, 10, y=5)
    assert result == 15
