from __future__ import annotations

import numpy as np
import torch

from v10_candidates.patient_context_sequence import (
    ACTION_RUN_BLOCKS,
    ACTION_RUN_COUNT,
    CALIBRATION_RESIDUALS,
    RESPONSE_BLOCKS,
    SETTLING_BLOCKS,
    FeedForwardCapacityEstimator,
    SequentialCapacityEstimator,
    cyclic_residual_schedule,
    regression_metrics,
    trainable_parameter_count,
)


def test_cyclic_schedule_covers_grid_and_complete_session() -> None:
    schedules = [cyclic_residual_schedule(root) for root in range(16)]
    assert all(len(schedule) == ACTION_RUN_COUNT for schedule in schedules)
    assert all(set(CALIBRATION_RESIDUALS).issubset(schedule) for schedule in schedules)
    assert ACTION_RUN_BLOCKS == SETTLING_BLOCKS + RESPONSE_BLOCKS == 5
    assert ACTION_RUN_COUNT * ACTION_RUN_BLOCKS == 50
    assert schedules[0] != schedules[1]


def test_estimators_have_equal_capacity_and_expected_shapes() -> None:
    feedforward = FeedForwardCapacityEstimator(19)
    sequential = SequentialCapacityEstimator(19)
    assert trainable_parameter_count(feedforward) == 1810
    assert trainable_parameter_count(sequential) == 1810
    assert feedforward(torch.zeros(3, 19)).shape == (3, 2)
    assert sequential(torch.zeros(3, 4, 19)).shape == (3, 2)


def test_regression_metrics_report_joint_and_overall_errors() -> None:
    targets = np.asarray([[0.2, 0.5], [0.8, 0.2]])
    predictions = targets + np.asarray([[0.1, -0.1], [-0.1, 0.1]])
    metrics = regression_metrics(targets, predictions)
    assert np.isclose(metrics["overall"]["rmse"], 0.1)
    assert np.isclose(metrics["overall"]["mae"], 0.1)
    assert set(metrics["joints"]) == {"shoulder", "elbow"}
