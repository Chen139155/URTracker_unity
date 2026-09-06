from __future__ import annotations

import torch

from v10_candidates.patient_task_response import (
    TASK_RESPONSE_NAMES,
    LatestTaskResponseEstimator,
    SequentialTaskResponseEstimator,
    trainable_parameter_count,
)


def test_task_response_estimators_accept_deployable_history_and_action() -> None:
    latest = LatestTaskResponseEstimator(19)
    sequential = SequentialTaskResponseEstimator(19)
    action = torch.zeros(3, 1)
    assert latest(torch.zeros(3, 19), action).shape == (3, len(TASK_RESPONSE_NAMES))
    assert sequential(torch.zeros(3, 4, 19), action).shape == (
        3,
        len(TASK_RESPONSE_NAMES),
    )
    assert trainable_parameter_count(latest) == 1893
    assert trainable_parameter_count(sequential) == 1909


def test_task_response_targets_are_observable_mechanical_quantities() -> None:
    assert TASK_RESPONSE_NAMES == (
        "mean_tracking_error_m",
        "final_error_x_m",
        "final_error_y_m",
        "mean_motion_force_n",
        "mean_correction_force_n",
    )
