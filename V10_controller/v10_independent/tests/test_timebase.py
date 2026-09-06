import pytest

from v10_env.timebase import FixedRateTimebase, TimeWindowMean


def test_timebase_uses_measured_adjacent_dt() -> None:
    timebase = FixedRateTimebase(50.0)
    first = timebase.update(10.0)
    second = timebase.update(10.018)
    third = timebase.update(10.065)
    assert first.dt_seconds == pytest.approx(0.02)
    assert not first.valid_for_derivative
    assert second.dt_seconds == pytest.approx(0.018)
    assert second.valid_for_derivative
    assert third.dt_seconds == pytest.approx(0.047)
    assert third.deadline_lateness_seconds > 0.0
    assert third.missed_periods >= 1


def test_time_window_uses_seconds_not_sample_count() -> None:
    window = TimeWindowMean(1.0)
    window.append(0.0, 1.0)
    window.append(0.8, 3.0)
    assert window.mean == pytest.approx(2.0)
    window.append(1.2, 5.0)
    assert window.sample_count == 2
    assert window.mean == pytest.approx(4.0)
    assert window.std == pytest.approx(1.0)


def test_timebase_rejects_nonmonotonic_timestamps() -> None:
    timebase = FixedRateTimebase(50.0)
    timebase.update(1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        timebase.update(1.0)
