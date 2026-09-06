from __future__ import annotations

import numpy as np

from v10_bridge.action_contract import ActionContract
from v10_candidates.balanced_gaze_challenge import (
    FrozenMechanicalChallengeController,
    RegisteredChallenge,
)
from v10_candidates.continuous_task_first import TaskMode
from v10_candidates.continuous_task_first_sac import ContinuousPolicyDecision


class _MechanicalProbe:
    def __init__(self) -> None:
        self.observations = []

    def decide(self, observations, *_args, mode, **_kwargs):
        self.observations.append(np.asarray(observations).copy())
        return ContinuousPolicyDecision(
            selected_normalized_target=0.0,
            actor_normalized_target=0.0,
            recovery_normalized_target=0.0,
            selected_residual_target=0.2,
            actor_residual_target=0.2,
            recovery_residual_target=0.2,
            actor_tracking_first=0.0,
            actor_tracking_second=0.0,
            recovery_tracking_value=0.0,
            actor_proposal_feasible=True,
            recovery_refined=False,
            selection_branch="base",
            mode=mode.value,
        )


def _controller(event=2, amplitude=0.4):
    probe = _MechanicalProbe()
    controller = FrozenMechanicalChallengeController(
        probe,
        action_contract=ActionContract("k_coupled_d_fixed_m_dk_m080_p120"),
        challenge=RegisteredChallenge(event, amplitude),
    )
    return controller, probe


def _step(controller, mode=TaskMode.THERAPY, current=0.3):
    observations = np.zeros((40, 13), dtype=np.float32)
    observations[:, 0] = 9.0
    observations[:, 1:] = np.arange(12, dtype=np.float32)
    return controller.decide(
        observations,
        np.zeros((40, 1), dtype=np.float32),
        np.ones(40, dtype=np.float32),
        mode=mode,
        current_applied_residual=current,
        deterministic=True,
    )


def test_challenge_is_relative_and_held_for_five_decisions():
    controller, probe = _controller()
    decisions = [_step(controller) for _ in range(8)]
    assert np.allclose(
        [row.selected_residual_target for row in decisions[2:7]],
        [-0.1] * 5,
        atol=1e-12,
        rtol=0.0,
    )
    assert decisions[1].selection_branch == "base"
    assert decisions[7].selection_branch == "base"
    assert controller.audit()["challenge_decisions_emitted"] == 5
    assert all(values.shape[1] == 12 for values in probe.observations)
    assert all(np.all(values[:, 0] == 0.0) for values in probe.observations)


def test_recovery_event_is_ineligible_and_does_not_override_b():
    controller, _ = _controller(event=0)
    decisions = [_step(controller, mode=TaskMode.RECOVERY) for _ in range(6)]
    assert all(row.selection_branch == "base" for row in decisions)
    assert controller.audit()["event_mode"] == "recovery"
    assert controller.audit()["challenge_decisions_emitted"] == 0


def test_insufficient_lower_headroom_is_ineligible_not_clipped():
    controller, _ = _controller(event=0, amplitude=0.6)
    decisions = [_step(controller, current=-0.4) for _ in range(6)]
    assert all(row.selection_branch == "base" for row in decisions)
    assert not controller.audit()["full_headroom"]
    assert controller.audit()["challenge_target_residual"] is None
