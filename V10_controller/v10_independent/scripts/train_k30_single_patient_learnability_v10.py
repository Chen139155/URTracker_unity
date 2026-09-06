"""Run the approved 100-episode K30 single-patient learnability experiment."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_K30_SINGLE_PATIENT_LEARNABILITY_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_K30_SINGLE_PATIENT_LEARNABILITY.json"
MODEL = ROOT / "reports" / "E1_K30_SINGLE_PATIENT_LEARNABILITY.model.pt"
TRAINING_CHECKPOINT = (
    ROOT / "reports" / "E1_K30_SINGLE_PATIENT_LEARNABILITY.training_checkpoint.pt"
)
PROGRESS_EPISODES = (20, 40, 60, 80)


def run() -> dict:
    return base.run(
        base.CONFIG,
        config_override=k30._temporary_k30_config(),
        contract_path=CONTRACT,
        report_path=REPORT,
        model_path=MODEL,
        training_checkpoint_path=TRAINING_CHECKPOINT,
        runner_source_path=Path(__file__),
        scope="temporary K30 single-patient 100-episode learnability experiment",
        require_ordered_trace_gate=True,
        secondary_objective="maximum_patient_active_task_support",
        mechanism_diagnostic_only=True,
        run_branch_diagnostic=False,
        retain_model=False,
        train_episodes=100,
        warmup_episodes=16,
        updates_per_episode=50,
        replay_capacity=8192,
        stratified_warmup=True,
        entropy_fraction_start=0.80,
        entropy_fraction_end=0.20,
        progress_evaluation_episodes=PROGRESS_EPISODES,
        run_maximum_assistance_validation=False,
        descriptive_baseline_reference=(
            "reports/E1_K30_PAPER_METRICS_FROZEN_REPLAY.json"
        ),
    )


def main() -> int:
    report = run()
    learned = report["validation"]["learned"]
    curve = report["training"]["progress_evaluations"]
    print(
        json.dumps(
            {
                "mechanism_integrity_passed": report["all_gates_passed"],
                "failed_integrity_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "training": {
                    "episodes": report["training"]["episode_count"],
                    "decisions": report["training"]["decision_count"],
                    "updates": report["training"]["joint_update_count"],
                    "replay_size": report["training"]["replay_size"],
                    "final_alpha": report["training"]["final_alpha"],
                    "final_entropy": report["training"]["final_entropy"],
                },
                "progress": [
                    {
                        "episode": row["episode_number"],
                        "updates": row["joint_update_count"],
                        "alpha": row["alpha"],
                        "target_entropy_fraction": row[
                            "target_entropy_fraction"
                        ],
                        "recovery_rate": row["validation"]["recovery_rate"],
                        "post_recovery_median_m": row["validation"][
                            "post_recovery_median_tracking_error_m"
                        ],
                    }
                    for row in curve
                ],
                "final": {
                    "recovery_rate": learned["recovery_rate"],
                    "post_recovery_median_m": learned[
                        "post_recovery_median_tracking_error_m"
                    ],
                    "post_recovery_fraction_within_20mm": learned[
                        "post_recovery_fraction_within_20mm"
                    ],
                    "post_recovery_patient_support_n": learned[
                        "post_recovery_mean_patient_active_task_support_n"
                    ],
                    "post_recovery_patient_support_share": learned[
                        "post_recovery_mean_patient_active_support_share"
                    ],
                    "post_recovery_robot_support_n": learned[
                        "post_recovery_mean_robot_task_support_n"
                    ],
                    "mean_delta_k": learned["mean_executed_residual"],
                },
                "formal_model_retained": report["model_retained"],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
