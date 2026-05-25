"""Tests for agent_retry_policy."""

from __future__ import annotations

import random

import pytest

from agent_retry_policy import RetryPolicy, RetryState

# ---------------------------------------------------------------------------
# RetryPolicy defaults
# ---------------------------------------------------------------------------


def test_default_max_attempts():
    assert RetryPolicy().max_attempts == 3


def test_default_base_delay():
    assert RetryPolicy().base_delay == 1.0


def test_default_max_delay():
    assert RetryPolicy().max_delay == 60.0


def test_default_backoff_factor():
    assert RetryPolicy().backoff_factor == 2.0


def test_default_jitter():
    assert RetryPolicy().jitter is True


# ---------------------------------------------------------------------------
# RetryPolicy.no_retry()
# ---------------------------------------------------------------------------


def test_no_retry_max_attempts():
    p = RetryPolicy.no_retry()
    assert p.max_attempts == 1


def test_no_retry_no_jitter():
    p = RetryPolicy.no_retry()
    assert p.jitter is False


def test_no_retry_should_retry_false():
    p = RetryPolicy.no_retry()
    assert p.should_retry(1) is False


# ---------------------------------------------------------------------------
# RetryPolicy.linear()
# ---------------------------------------------------------------------------


def test_linear_default_attempts():
    p = RetryPolicy.linear()
    assert p.max_attempts == 3


def test_linear_constant_delay():
    rng = random.Random(0)
    p = RetryPolicy.linear(3, delay=2.0, jitter=False)
    # backoff_factor=1 and max_delay=delay means all attempts get same delay
    d1 = p.delay_for(1, _rng=rng)
    d2 = p.delay_for(2, _rng=rng)
    assert d1 == pytest.approx(d2)
    assert d1 == pytest.approx(2.0)


def test_linear_no_jitter_by_default():
    p = RetryPolicy.linear()
    assert p.jitter is False


# ---------------------------------------------------------------------------
# RetryPolicy.exponential()
# ---------------------------------------------------------------------------


def test_exponential_defaults():
    p = RetryPolicy.exponential()
    assert p.max_attempts == 5
    assert p.base_delay == 1.0
    assert p.backoff_factor == 2.0
    assert p.jitter is True


def test_exponential_custom():
    p = RetryPolicy.exponential(max_attempts=3, base_delay=0.5, max_delay=10.0)
    assert p.max_attempts == 3
    assert p.base_delay == 0.5


# ---------------------------------------------------------------------------
# delay_for()
# ---------------------------------------------------------------------------


def test_delay_for_attempt_1_no_jitter():
    p = RetryPolicy(base_delay=1.0, backoff_factor=2.0, jitter=False)
    assert p.delay_for(1) == pytest.approx(1.0)


def test_delay_for_attempt_2_no_jitter():
    p = RetryPolicy(base_delay=1.0, backoff_factor=2.0, jitter=False)
    assert p.delay_for(2) == pytest.approx(2.0)


def test_delay_for_attempt_3_no_jitter():
    p = RetryPolicy(base_delay=1.0, backoff_factor=2.0, jitter=False)
    assert p.delay_for(3) == pytest.approx(4.0)


def test_delay_for_capped_at_max():
    p = RetryPolicy(base_delay=1.0, backoff_factor=2.0, max_delay=3.0, jitter=False)
    assert p.delay_for(5) == pytest.approx(3.0)


def test_delay_for_jitter_positive():
    rng = random.Random(42)
    p = RetryPolicy(base_delay=1.0, backoff_factor=2.0, jitter=True)
    d = p.delay_for(1, _rng=rng)
    assert d >= 1.0  # jitter is additive


def test_delay_for_zero_base():
    p = RetryPolicy(base_delay=0.0, jitter=False)
    assert p.delay_for(1) == pytest.approx(0.0)


def test_delay_for_no_retry_policy():
    p = RetryPolicy.no_retry()
    assert p.delay_for(1) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# should_retry()
# ---------------------------------------------------------------------------


def test_should_retry_within_limit():
    p = RetryPolicy(max_attempts=3)
    assert p.should_retry(1) is True
    assert p.should_retry(2) is True


def test_should_retry_at_limit():
    p = RetryPolicy(max_attempts=3)
    assert p.should_retry(3) is False


def test_should_retry_beyond_limit():
    p = RetryPolicy(max_attempts=3)
    assert p.should_retry(10) is False


# ---------------------------------------------------------------------------
# to_dict()
# ---------------------------------------------------------------------------


def test_to_dict_keys():
    d = RetryPolicy().to_dict()
    assert "max_attempts" in d
    assert "base_delay" in d
    assert "max_delay" in d
    assert "backoff_factor" in d
    assert "jitter" in d


def test_to_dict_values():
    p = RetryPolicy(max_attempts=5, base_delay=2.0, jitter=False)
    d = p.to_dict()
    assert d["max_attempts"] == 5
    assert d["base_delay"] == 2.0
    assert d["jitter"] is False


# ---------------------------------------------------------------------------
# RetryState
# ---------------------------------------------------------------------------


def test_state_initial_attempt():
    state = RetryState(RetryPolicy(max_attempts=3))
    assert state.attempt == 0


def test_state_next_returns_true_when_retries_remain():
    state = RetryState(RetryPolicy(max_attempts=3))
    assert state.next() is True  # attempt 1 -> 2 retries remain


def test_state_next_returns_false_when_exhausted():
    state = RetryState(RetryPolicy(max_attempts=2))
    state.next()  # attempt 1 done
    assert state.next() is False  # attempt 2 done, no more


def test_state_attempt_increments():
    state = RetryState(RetryPolicy(max_attempts=5))
    state.next()
    state.next()
    assert state.attempt == 2


def test_state_delay_positive_with_no_jitter():
    rng = random.Random(0)
    p = RetryPolicy(base_delay=1.0, backoff_factor=2.0, jitter=False)
    state = RetryState(p, _rng=rng)
    state.next()
    assert state.delay() >= 1.0


def test_state_remaining_decreases():
    state = RetryState(RetryPolicy(max_attempts=4))
    assert state.remaining() == 3
    state.next()
    assert state.remaining() == 2
    state.next()
    assert state.remaining() == 1


def test_state_is_exhausted_false_initially():
    assert RetryState(RetryPolicy(max_attempts=3)).is_exhausted() is False


def test_state_is_exhausted_after_last():
    state = RetryState(RetryPolicy(max_attempts=2))
    state.next()
    state.next()
    assert state.is_exhausted() is True


def test_state_reset():
    state = RetryState(RetryPolicy(max_attempts=3))
    state.next()
    state.next()
    state.reset()
    assert state.attempt == 0
    assert state.remaining() == 2


def test_state_policy_property():
    p = RetryPolicy(max_attempts=7)
    state = RetryState(p)
    assert state.policy is p


def test_state_repr():
    state = RetryState(RetryPolicy(max_attempts=3))
    r = repr(state)
    assert "attempt=0" in r
    assert "max=3" in r


def test_no_retry_state_exhausted_after_one_next():
    state = RetryState(RetryPolicy.no_retry())
    assert state.next() is False
    assert state.is_exhausted() is True


def test_remaining_never_negative():
    state = RetryState(RetryPolicy(max_attempts=1))
    state.next()
    state.next()
    state.next()
    assert state.remaining() == 0


# ---------------------------------------------------------------------------
# Full retry loop simulation
# ---------------------------------------------------------------------------


def test_retry_loop_succeeds_on_first():
    p = RetryPolicy(max_attempts=3, jitter=False)
    _state = RetryState(p)
    calls = 0

    for _ in range(p.max_attempts):
        calls += 1
        break  # success on first attempt

    assert calls == 1


def test_retry_loop_exhausts():
    p = RetryPolicy(max_attempts=3, jitter=False)
    state = RetryState(p)
    calls = 0

    while True:
        calls += 1
        if not state.next():
            break

    assert calls == 3
    assert state.is_exhausted() is True
