import numpy as np

from scripts.audit_action_response_observability_v10 import (
    _command,
    _first_difference_index,
)


def test_probe_schedule_reuses_prior_four_second_withdrawal():
    assert np.array_equal(_command(None, 2.0), np.asarray([1.0], dtype=np.float32))
    assert np.array_equal(_command(2.0, 2.0), np.asarray([-1.0], dtype=np.float32))
    assert np.array_equal(_command(2.0, 6.0), np.asarray([-1.0], dtype=np.float32))
    assert np.array_equal(_command(2.0, 6.02), np.asarray([1.0], dtype=np.float32))


def test_first_difference_uses_exact_stored_values():
    left = np.zeros((5, 3), dtype=np.float32)
    right = left.copy()
    right[3, 1] = np.nextafter(np.float32(0.0), np.float32(1.0))
    assert _first_difference_index(left, right) == 3
    assert _first_difference_index(left, right, start=4) is None
