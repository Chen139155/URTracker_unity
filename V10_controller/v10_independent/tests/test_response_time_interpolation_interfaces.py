import numpy as np

from scripts.train_k30_continuous_nine_cell_reproduction_v10 import (
    _causal_coverage_target,
)
from v10_candidates.action_conditioned_training import (
    ActionConditionedScenario,
)


def test_causal_coverage_state_machine() -> None:
    assert (
        _causal_coverage_target(
            event_seen=False, response_triggered=False, low_decisions=0
        )
        == 1.0
    )
    assert (
        _causal_coverage_target(
            event_seen=True, response_triggered=False, low_decisions=0
        )
        == -1.0
    )
    assert (
        _causal_coverage_target(
            event_seen=True, response_triggered=True, low_decisions=1
        )
        is None
    )
    assert (
        _causal_coverage_target(
            event_seen=True, response_triggered=False, low_decisions=8
        )
        is None
    )


def test_response_confirmation_is_scenario_metadata_not_observation() -> None:
    scenario = ActionConditionedScenario(
        scenario_id=0,
        group_id=0,
        seed=1,
        ability=0.5,
        response_branch="challenge_responsive",
        low_recruitment_fraction=0.5,
        initial_phase_rad=0.0,
        trajectory_period_seconds=8.0,
        response_confirmation_seconds=0.75,
    )
    assert np.isclose(scenario.response_confirmation_seconds, 0.75)
