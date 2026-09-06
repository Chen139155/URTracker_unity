"""Run the approved 40-episode K30 tracking-block closed-loop validation."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402


CONTRACT = (
    ROOT / "docs" / "V10_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION_CONTRACT.md"
)
REPORT = (
    ROOT / "reports" / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.json"
)
MODEL = (
    ROOT / "reports" / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.model.pt"
)
TRAINING_CHECKPOINT = (
    ROOT
    / "reports"
    / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.training_checkpoint.pt"
)
INITIAL_REFERENCE = (
    ROOT / "reports" / "E1_K30_INITIAL_ACTION_COUNTERFACTUAL_DIAGNOSTIC.json"
)


def _outside_start_decisions(episode: dict) -> list[dict]:
    trace = episode["decision_trace"]
    rows = [trace[0]]
    rows.extend(
        trace[index]
        for index in range(1, len(trace))
        if trace[index - 1]["tracking_error_trace_m"][-1] > base.TOLERANCE_M
    )
    return rows


def _qualified_start_decisions(episode: dict) -> list[dict]:
    trace = episode["decision_trace"]
    return [
        trace[index]
        for index in range(1, len(trace))
        if trace[index - 1]["tracking_error_trace_m"][-1] <= base.TOLERANCE_M
    ]


def run() -> dict:
    reference = json.loads(INITIAL_REFERENCE.read_text(encoding="utf-8"))
    physical_initial_none_qualify = bool(
        len(reference["phases"]) == 4
        and all(
            not any(
                branch["first_block_qualified"] for branch in phase["branches"]
            )
            for phase in reference["phases"]
        )
    )
    report = base.run(
        base.CONFIG,
        config_override=k30._temporary_k30_config(),
        contract_path=CONTRACT,
        report_path=REPORT,
        model_path=MODEL,
        training_checkpoint_path=TRAINING_CHECKPOINT,
        runner_source_path=Path(__file__),
        scope="temporary K30 one-step tracking-block 40-episode validation",
        require_ordered_trace_gate=True,
        secondary_objective="maximum_patient_active_task_support",
        mechanism_diagnostic_only=True,
        run_branch_diagnostic=False,
        retain_model=False,
        train_episodes=40,
        warmup_episodes=16,
        updates_per_episode=50,
        replay_capacity=8192,
        stratified_warmup=True,
        entropy_fraction_start=0.80,
        entropy_fraction_end=0.20,
        progress_evaluation_episodes=(),
        run_maximum_assistance_validation=False,
        descriptive_baseline_reference=(
            "reports/E1_K30_PAPER_METRICS_FROZEN_REPLAY.json"
        ),
        record_learned_policy_decision_diagnostics=True,
    )
    episodes = report["validation"]["learned"]["episodes"]
    initial_decisions = [episode["decision_trace"][0] for episode in episodes]
    outside_rows = [
        row for episode in episodes for row in _outside_start_decisions(episode)
    ]
    qualified_rows_by_episode = [
        _qualified_start_decisions(episode) for episode in episodes
    ]
    all_policy_rows = [
        row for episode in episodes for row in episode["decision_trace"]
    ]
    mechanism_gates = {
        "paired_reference_confirms_no_initial_action_block_qualified": (
            physical_initial_none_qualify
        ),
        "all_four_initial_decisions_have_no_predicted_feasible_action": all(
            not row["policy_decision"]["has_feasible_action"]
            for row in initial_decisions
        ),
        "all_out_of_tolerance_start_decisions_use_tracking_recovery": all(
            row["policy_decision"]["selection_branch"]
            == "tracking_recovery_fallback"
            for row in outside_rows
        ),
        "all_validation_sessions_recover": all(
            episode["recovered_within_session"] for episode in episodes
        ),
        "every_session_uses_patient_support_after_qualification": all(
            any(
                row["policy_decision"]["selection_branch"]
                == "qualified_patient_support"
                for row in rows
            )
            for rows in qualified_rows_by_episode
        ),
        "all_selected_actions_match_recorded_masked_argmax": all(
            row["policy_decision"]["selected_matches_masked_argmax"]
            for row in all_policy_rows
        ),
        "tracking_target_profile_is_one_step_block": (
            report["algorithm"]["tracking_target_profile"]
            == "next_decision_block_violation_fraction"
        ),
        "diagnostic_checkpoint_only_no_formal_model": (
            not report["model_retained"] and not MODEL.exists()
        ),
    }
    report["base_integrity_gates_passed"] = bool(report["all_gates_passed"])
    report["mechanism_gates"] = {
        key: bool(value) for key, value in mechanism_gates.items()
    }
    report["primary_gates"].update(report["mechanism_gates"])
    base.assert_patient_specific_primary_gates(report["primary_gates"])
    report["all_gates_passed"] = bool(all(report["primary_gates"].values()))
    report["decision"] = (
        "one-step tracking-block closed-loop mechanism passed"
        if report["all_gates_passed"]
        else "stop; one-step tracking-block closed-loop mechanism failed"
    )
    report["validation_branch_summary"] = [
        {
            "episode_index": episode["episode_index"],
            "initial_phase_rad": episode["initial_phase_rad"],
            "initial_delta_k": episode["decision_trace"][0]["executed_delta_k"],
            "recovery_time_seconds": episode["recovery_time_seconds"],
            "tracking_recovery_decision_count": sum(
                row["policy_decision"]["selection_branch"]
                == "tracking_recovery_fallback"
                for row in episode["decision_trace"]
            ),
            "qualified_patient_support_decision_count": sum(
                row["policy_decision"]["selection_branch"]
                == "qualified_patient_support"
                for row in episode["decision_trace"]
            ),
            "post_recovery_median_tracking_error_m": episode[
                "post_recovery_median_tracking_error_m"
            ],
            "post_recovery_fraction_above_20mm": episode[
                "post_recovery_fraction_above_20mm"
            ],
            "mean_delta_k": episode["mean_executed_residual"],
        }
        for episode in episodes
    ]
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    report = run()
    learned = report["validation"]["learned"]
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_primary_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "training": {
                    "episodes": report["training"]["episode_count"],
                    "decisions": report["training"]["decision_count"],
                    "updates": report["training"]["joint_update_count"],
                    "final_alpha": report["training"]["final_alpha"],
                    "final_entropy": report["training"]["final_entropy"],
                },
                "validation": {
                    "recovery_rate": learned["recovery_rate"],
                    "post_recovery_fraction_within_20mm": learned[
                        "post_recovery_fraction_within_20mm"
                    ],
                    "post_recovery_patient_support_n": learned[
                        "post_recovery_mean_patient_active_task_support_n"
                    ],
                    "post_recovery_robot_support_n": learned[
                        "post_recovery_mean_robot_task_support_n"
                    ],
                    "mean_delta_k": learned["mean_executed_residual"],
                },
                "branch_summary": report["validation_branch_summary"],
                "report": str(REPORT),
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
