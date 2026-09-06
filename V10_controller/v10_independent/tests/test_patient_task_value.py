from __future__ import annotations

import torch

from v10_candidates.patient_task_value import (
    TASK_VALUE_TARGET_NAMES,
    LatestTaskValueEstimator,
    SequentialTaskValueEstimator,
)


def test_task_value_estimators_include_robot_contribution_and_existing_return() -> None:
    assert TASK_VALUE_TARGET_NAMES[-2:] == (
        "mean_robot_force_n",
        "discounted_run_return",
    )
    action = torch.zeros(4, 1)
    assert LatestTaskValueEstimator(19)(torch.zeros(4, 19), action).shape == (4, 7)
    assert SequentialTaskValueEstimator(19)(torch.zeros(4, 4, 19), action).shape == (
        4,
        7,
    )
