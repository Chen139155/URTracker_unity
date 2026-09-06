"""Run the approved K30 patient-support task-first mechanism diagnostic."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_K30_PATIENT_SUPPORT_PILOT_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_K30_PATIENT_SUPPORT_PILOT.json"
MODEL = ROOT / "reports" / "E1_K30_PATIENT_SUPPORT_PILOT.model.pt"
TRAINING_CHECKPOINT = (
    ROOT / "reports" / "E1_K30_PATIENT_SUPPORT_PILOT.training_checkpoint.pt"
)


def run() -> dict:
    return base.run(
        base.CONFIG,
        config_override=k30._temporary_k30_config(),
        contract_path=CONTRACT,
        report_path=REPORT,
        model_path=MODEL,
        training_checkpoint_path=TRAINING_CHECKPOINT,
        runner_source_path=Path(__file__),
        scope="temporary K30 task-first patient-active-support mechanism diagnostic",
        require_ordered_trace_gate=True,
        secondary_objective="maximum_patient_active_task_support",
        mechanism_diagnostic_only=True,
        run_branch_diagnostic=False,
        retain_model=False,
    )


def main() -> int:
    report = run()
    learned = report["validation"]["learned"]
    maximum = report["validation"]["descriptive_maximum_assistance"]
    print(
        json.dumps(
            {
                "mechanism_integrity_passed": report["all_gates_passed"],
                "failed_integrity_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "learned_recovery_rate": learned["recovery_rate"],
                "learned_post_recovery_fraction_within_20mm": learned[
                    "post_recovery_fraction_within_20mm"
                ],
                "learned_post_recovery_patient_support_n": learned[
                    "post_recovery_mean_patient_active_task_support_n"
                ],
                "learned_post_recovery_patient_support_share": learned[
                    "post_recovery_mean_patient_active_support_share"
                ],
                "learned_post_recovery_robot_support_n": learned[
                    "post_recovery_mean_robot_task_support_n"
                ],
                "maximum_post_recovery_patient_support_n": maximum[
                    "post_recovery_mean_patient_active_task_support_n"
                ],
                "maximum_post_recovery_patient_support_share": maximum[
                    "post_recovery_mean_patient_active_support_share"
                ],
                "maximum_post_recovery_robot_support_n": maximum[
                    "post_recovery_mean_robot_task_support_n"
                ],
                "report": str(REPORT),
                "formal_model_retained": report["model_retained"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
