"""Monotonic, measured-time utilities for training and deployment parity."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque

import numpy as np


@dataclass(frozen=True)
class TimeStep:
    timestamp_seconds: float
    dt_seconds: float
    deadline_lateness_seconds: float
    missed_periods: int
    valid_for_derivative: bool


class FixedRateTimebase:
    """Track measured dt against absolute nominal deadlines.

    The class does not sleep and therefore works in both simulation and the
    real-robot loop.  A runtime scheduler may sleep until ``next_deadline`` and
    then pass the actual monotonic timestamp to :meth:`update`.
    """

    def __init__(
        self,
        nominal_hz: float,
        *,
        min_dt_ratio: float = 0.25,
        max_dt_ratio: float = 4.0,
    ) -> None:
        if not np.isfinite(nominal_hz) or nominal_hz <= 0.0:
            raise ValueError("nominal_hz must be finite and positive")
        self.period_seconds = 1.0 / float(nominal_hz)
        self.min_dt = min_dt_ratio * self.period_seconds
        self.max_dt = max_dt_ratio * self.period_seconds
        self._last_timestamp: float | None = None
        self._next_deadline: float | None = None

    @property
    def next_deadline(self) -> float | None:
        return self._next_deadline

    def reset(self) -> None:
        self._last_timestamp = None
        self._next_deadline = None

    def update(self, timestamp_seconds: float) -> TimeStep:
        timestamp = float(timestamp_seconds)
        if not np.isfinite(timestamp):
            raise ValueError("timestamp_seconds must be finite")

        if self._last_timestamp is None:
            self._last_timestamp = timestamp
            self._next_deadline = timestamp + self.period_seconds
            return TimeStep(
                timestamp_seconds=timestamp,
                dt_seconds=self.period_seconds,
                deadline_lateness_seconds=0.0,
                missed_periods=0,
                valid_for_derivative=False,
            )

        if timestamp <= self._last_timestamp:
            raise ValueError("timestamps must be strictly increasing")

        dt = timestamp - self._last_timestamp
        deadline = float(self._next_deadline)
        lateness = max(0.0, timestamp - deadline)
        missed = max(0, int(math.floor(lateness / self.period_seconds)))

        while self._next_deadline <= timestamp:
            self._next_deadline += self.period_seconds

        self._last_timestamp = timestamp
        return TimeStep(
            timestamp_seconds=timestamp,
            dt_seconds=dt,
            deadline_lateness_seconds=lateness,
            missed_periods=missed,
            valid_for_derivative=self.min_dt <= dt <= self.max_dt,
        )


class TimeWindowMean:
    """Mean over a time-duration window rather than a sample-count window."""

    def __init__(self, duration_seconds: float) -> None:
        if not np.isfinite(duration_seconds) or duration_seconds <= 0.0:
            raise ValueError("duration_seconds must be finite and positive")
        self.duration_seconds = float(duration_seconds)
        self._samples: Deque[tuple[float, float]] = deque()

    def clear(self) -> None:
        self._samples.clear()

    def append(self, timestamp_seconds: float, value: float) -> float:
        timestamp = float(timestamp_seconds)
        sample = float(value)
        if not np.isfinite(timestamp) or not np.isfinite(sample):
            raise ValueError("timestamp and value must be finite")
        if self._samples and timestamp <= self._samples[-1][0]:
            raise ValueError("window timestamps must be strictly increasing")
        self._samples.append((timestamp, sample))
        cutoff = timestamp - self.duration_seconds
        while len(self._samples) > 1 and self._samples[0][0] < cutoff:
            self._samples.popleft()
        return self.mean

    @property
    def mean(self) -> float:
        if not self._samples:
            raise RuntimeError("time window is empty")
        return float(np.mean([value for _, value in self._samples]))

    @property
    def std(self) -> float:
        if not self._samples:
            raise RuntimeError("time window is empty")
        return float(np.std([value for _, value in self._samples]))

    @property
    def sample_count(self) -> int:
        return len(self._samples)
