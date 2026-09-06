from __future__ import annotations

import numpy as np

from continue_v10_10hz_complete_a_after_registered_shift_fix import (
    RegisteredOnsetGazeDelay,
)


class _CaptureLearner:
    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    def decide(self, observations, previous_actions, valid, **kwargs):
        self.inputs.append(np.asarray(observations, dtype=float).copy())
        return kwargs


def _history(decision: int, steps: int = 4):
    valid_count = min(decision + 1, steps)
    valid = np.zeros(steps, dtype=np.float32)
    valid[-valid_count:] = 1.0
    observations = np.zeros((steps, 13), dtype=np.float32)
    first_global = decision - valid_count + 1
    for offset, slot in enumerate(range(steps - valid_count, steps)):
        global_index = first_global + offset
        observations[slot, 0] = float(global_index)
        observations[slot, 1:] = float(100 + global_index)
    previous = np.zeros((steps, 1), dtype=np.float32)
    return observations, previous, valid


def test_registered_shift_preserves_pre_onset_and_all_mechanics() -> None:
    learner = _CaptureLearner()
    wrapper = RegisteredOnsetGazeDelay(
        learner,
        registered_onset_seconds=0.5,
        decision_seconds=0.1,
        delay_decisions=2,
    )
    originals = []
    for decision in range(7):
        observations, previous, valid = _history(decision)
        originals.append(observations.copy())
        wrapper.decide(
            observations,
            previous,
            valid,
            mode="therapy",
            current_applied_residual=0.0,
            deterministic=True,
        )

    for decision in range(5):
        assert np.array_equal(learner.inputs[decision], originals[decision])
    assert np.array_equal(learner.inputs[5][:, 1:], originals[5][:, 1:])
    assert learner.inputs[5][-1, 0] == originals[5][-3, 0]
    assert learner.inputs[6][-1, 0] == originals[6][-3, 0]
    assert all(
        row["maximum_pre_onset_gaze_difference"] == 0.0
        and row["maximum_mechanical_input_difference"] == 0.0
        for row in wrapper.audit
    )
