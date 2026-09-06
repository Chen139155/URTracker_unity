"""Run the isolated K30 task-first discrete closed-loop learning pilot."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.approved_simulation import approved_simulation_config  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
CONTRACT = (
    ROOT
    / "docs"
    / "V10_K30_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT_CONTRACT.md"
)
REPORT = (
    ROOT / "reports" / "E1_K30_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT.json"
)
MODEL = (
    ROOT / "reports" / "E1_K30_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT.model.pt"
)
TRAINING_CHECKPOINT = (
    ROOT
    / "reports"
    / "E1_K30_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT.training_checkpoint.pt"
)
K0 = 30.0
D0 = 4.488365792853191


def _temporary_k30_config() -> V10EnvConfig:
    """Compatibility alias for the approved gaze-capable simulation config."""

    source = approved_simulation_config("A")
    registered = np.asarray(
        base.ActionContract(source.action_profile).calibration_residual_grid,
        dtype=np.float64,
    )
    if not np.array_equal(registered, base.RESIDUAL_GRID):
        raise RuntimeError("K30 pilot requires the approved eight-action profile")
    candidate = source
    damping_ratio = candidate.base_d_n_s_per_m / (
        2.0 * np.sqrt(candidate.base_k_n_per_m * candidate.base_m_kg)
    )
    if not np.isclose(damping_ratio, 1.0, atol=1e-12, rtol=0.0):
        raise RuntimeError("temporary K30 damping ratio is not one")
    return candidate


def run() -> dict:
    return base.run(
        CONFIG,
        config_override=_temporary_k30_config(),
        contract_path=CONTRACT,
        report_path=REPORT,
        model_path=MODEL,
        training_checkpoint_path=TRAINING_CHECKPOINT,
        runner_source_path=Path(__file__),
        scope="temporary K30 task-first discrete closed-loop learning pilot",
        require_ordered_trace_gate=True,
    )


def main() -> int:
    report = run()
    learned = report["validation"]["learned"]
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "learned_recovery_rate": learned["recovery_rate"],
                "learned_post_recovery_median_tracking_error_m": learned[
                    "post_recovery_median_tracking_error_m"
                ],
                "learned_post_recovery_mean_robot_force_n": learned[
                    "post_recovery_mean_robot_force_n"
                ],
                "report": str(REPORT),
                "model_retained": report["model_retained"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
