from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_v10_source60_start1097_one_grid_counterfactual as audit
from v10_bridge.action_contract import ActionContract
from v10_candidates.continuous_task_first import TaskMode
from v10_candidates.continuous_task_first_sac import ContinuousPolicyDecision


def _decision(residual: float = -0.725) -> ContinuousPolicyDecision:
    return ContinuousPolicyDecision(
        selected_normalized_target=0.0,
        actor_normalized_target=0.0,
        recovery_normalized_target=1.0,
        selected_residual_target=residual,
        actor_residual_target=residual,
        recovery_residual_target=1.2,
        actor_tracking_first=0.0,
        actor_tracking_second=0.0,
        recovery_tracking_value=0.0,
        actor_proposal_feasible=True,
        recovery_refined=False,
        selection_branch="qualified_continuous_candidate",
        mode="therapy",
    )


class _FakeLearner:
    def __init__(self, decision: ContinuousPolicyDecision) -> None:
        self.decision = decision

    def decide(self, *args, **kwargs):
        return replace(self.decision)


def _wrapper(*, index: int = 1, residual: float = -0.725):
    config = audit.no_gaze._no_gaze_config()
    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    return audit.OneGridCounterfactualLearner(
        _FakeLearner(_decision(residual)),
        contract,
        decision_index=index,
    ), contract


def test_only_registered_call_is_overridden_and_normalization_matches_contract():
    wrapper, contract = _wrapper(index=1)
    kwargs = {"mode": TaskMode.THERAPY}
    first = wrapper.decide(None, **kwargs)
    second = wrapper.decide(None, **kwargs)
    third = wrapper.decide(None, **kwargs)
    assert first.selected_residual_target == -0.725
    assert third.selected_residual_target == -0.725
    assert second.selected_residual_target == -0.8
    expected = float(contract.residual_to_normalized([-0.8])[0])
    assert np.isclose(second.selected_normalized_target, expected)
    assert second.selection_branch == "registered_one_grid_counterfactual"
    assert len(wrapper.override_records) == 1


def test_override_rejects_wrong_mode():
    wrapper, _ = _wrapper(index=0)
    with pytest.raises(RuntimeError, match="not in therapy mode"):
        wrapper.decide(None, mode=TaskMode.RECOVERY)


def test_override_rejects_changed_base_action():
    wrapper, _ = _wrapper(index=0, residual=-0.65)
    with pytest.raises(RuntimeError, match="base action changed"):
        wrapper.decide(None, mode=TaskMode.THERAPY)
