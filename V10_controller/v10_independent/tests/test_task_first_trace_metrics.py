from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_task_first_discrete_closed_loop_pilot_v10 as runner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


def test_one_decision_builds_complete_paper_aan_trace() -> None:
    config = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    env = runner._env(
        config,
        scheduler_seed=runner.VALIDATION_SCHEDULER_SEED,
        seed_namespace=runner.VALIDATION_SCENARIO_NAMESPACE,
        gaze_trials={48, 49, 50, 51},
    )
    try:
        observation, _ = env.reset(seed=runner.VALIDATION_SCHEDULER_SEED)
        action_index = 0
        next_observation, macro_reward, terminated, truncated, info = env.step(
            runner._normalized_grid(config)[action_index]
        )
    finally:
        env.close()
    assert not terminated and not truncated
    errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
    forces = np.asarray(info["macro_robot_forces_n"], dtype=np.float64)
    row = runner._decision_trace_row(
        config=config,
        decision_index=0,
        start_observation=observation,
        next_observation=next_observation,
        action_index=action_index,
        macro_reward=macro_reward,
        info=info,
        block_errors=errors,
        block_forces=forces,
        selection_mode="logging_smoke",
    )
    assert row["physical_sample_count"] == 25
    assert all(len(row[field]) == 25 for field in runner._PAPER_TRACE_FLOAT_FIELDS)
    metrics = runner._paper_aan_metrics([row])
    assert metrics["full_session"]["physical_sample_count"] == 25
    assert metrics["full_session"]["mean_patient_active_task_support_n"] >= 0.0
    assert metrics["full_session"]["mean_robot_task_support_n"] >= 0.0
    assert 0.0 <= metrics["full_session"][
        "patient_active_support_share_by_impulse"
    ] <= 1.0
