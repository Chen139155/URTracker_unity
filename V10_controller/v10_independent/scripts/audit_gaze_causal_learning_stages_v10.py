"""Route existing gaze evidence through pre-learner causal gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _interval_excludes_zero(interval: list[float]) -> bool:
    return bool(interval[0] > 0.0 or interval[1] < 0.0)


def main() -> None:
    source_names = {
        "early_information": "E0_GAZE_EVENT_EARLY_INFORMATION_AUDIT.json",
        "measured_response": "E0_GAZE_EVENT_RESPONSE_DISTRIBUTION_AUDIT.json",
        "local_action_interaction": (
            "E1_CONTROLLED_GAZE_LINEAR_ONSET_RESPONSE_AUDIT.json"
        ),
        "extended_action_interaction": (
            "E1_CONTROLLED_GAZE_LINEAR_ONSET_EXTENDED_RESPONSE_AUDIT.json"
        ),
        "persistent_action_interaction": (
            "E1_CONTROLLED_GAZE_LINEAR_ONSET_PERSISTENT_RESPONSE_AUDIT.json"
        ),
    }
    reports = {key: _load(name) for key, name in source_names.items()}
    early = reports["early_information"]
    measured = reports["measured_response"]
    action_reports = [
        reports["local_action_interaction"],
        reports["extended_action_interaction"],
        reports["persistent_action_interaction"],
    ]

    classification = early["classification"]
    future_error = early[
        "future_tracking_error_change_event_minus_matched_normal_m"
    ]
    summaries = measured["summaries"]
    tangential = summaries["event_minus_control_error_motion_0.5s"]
    movement_change = summaries["event_minus_control_error_change_norm_0.5s"]
    force_norm = summaries["event_minus_control_force_norm_0.5s"]

    level_1_pass = bool(early["all_gates_passed"])
    tracking_change_supported = future_error["pair_bootstrap_95_interval"][0] > 0.0
    tangential_response_supported = _interval_excludes_zero(
        tangential["trial_bootstrap_95_interval"]
    )
    force_response_supported = _interval_excludes_zero(
        force_norm["trial_bootstrap_95_interval"]
    )
    increased_movement_disturbance_supported = (
        movement_change["trial_bootstrap_95_interval"][0] > 0.0
    )
    level_2_strong_pass = bool(
        tracking_change_supported
        and tangential_response_supported
        and (force_response_supported or increased_movement_disturbance_supported)
    )
    level_3_pass = all(
        bool(report["gates"]["temporary_response_prefers_less_assistance"])
        and bool(report["gates"]["all_branches_remain_inside_recoverable_tracking_range"])
        for report in action_reports
    )
    learner_eligible = level_1_pass and level_2_strong_pass and level_3_pass

    stages = {
        "level_1_event_observability": {
            "status": "pass" if level_1_pass else "fail",
            "mechanical_grouped_auc": classification["mechanical_grouped_auc"],
            "multimodal_grouped_auc": classification["multimodal_grouped_auc"],
            "multimodal_minus_mechanical_auc": classification[
                "multimodal_minus_mechanical_auc"
            ],
            "difference_95_interval": classification[
                "group_bootstrap_95_interval"
            ],
        },
        "level_2_downstream_mechanical_consequence": {
            "status": "pass" if level_2_strong_pass else "partial_weak",
            "future_tracking_error_event_minus_matched_normal_m": future_error,
            "measured_task_tangential_response_0.5s": tangential,
            "measured_movement_change_norm_0.5s": movement_change,
            "measured_force_norm_response_0.5s": force_norm,
            "component_gates": {
                "future_tracking_change_supported": tracking_change_supported,
                "task_tangential_response_supported": tangential_response_supported,
                "force_response_supported": force_response_supported,
                "increased_movement_disturbance_supported": (
                    increased_movement_disturbance_supported
                ),
            },
            "interpretation": (
                "A small time-aligned tracking/tangential effect exists, but the "
                "measured records do not support a stable force or increased-"
                "movement disturbance response."
            ),
        },
        "level_3_action_interaction": {
            "status": "pass" if level_3_pass else "fail",
            "temporary_less_assistance_gate_by_horizon": [
                {
                    "source": source_names[key],
                    "action_window_seconds": report[
                        "candidate_action_window_seconds"
                    ],
                    "followup_seconds": report[
                        "zero_residual_followup_seconds"
                    ],
                    "event_minus_normal_best_delta_k": report[
                        "event_minus_normal_best_delta_k"
                    ],
                    "prefers_less_assistance": report["gates"][
                        "temporary_response_prefers_less_assistance"
                    ],
                    "recoverable_tracking": report["gates"][
                        "all_branches_remain_inside_recoverable_tracking_range"
                    ],
                }
                for key, report in zip(
                    (
                        "local_action_interaction",
                        "extended_action_interaction",
                        "persistent_action_interaction",
                    ),
                    action_reports,
                )
            ],
            "interpretation": (
                "No audited horizon produced a stable event-conditioned action "
                "preference; the persistent horizon also violated recoverable tracking."
            ),
        },
        "level_4_learner_fit": {
            "status": "not_run" if not learner_eligible else "eligible_not_run",
            "critic_training_started": False,
            "actor_training_started": False,
            "online_sac_steps": 0,
            "reason": (
                "pre-learner causal gates did not pass"
                if not learner_eligible
                else "all pre-learner gates passed"
            ),
        },
    }
    report = {
        "scope": "gaze_causal_learning_stage_diagnostic",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": "docs/V10_GAZE_CAUSAL_LEARNING_DIAGNOSTIC_CONTRACT.md",
        "existing_evidence_reused_without_rerun": True,
        "source_reports": source_names,
        "source_sha256": {
            key: _sha256(REPORTS / name) for key, name in source_names.items()
        },
        "stages": stages,
        "learner_eligible": learner_eligible,
        "training_started": False,
        "diagnosis": (
            "current_primary_bottleneck_is_weak_or_underdefined_prelearner_"
            "mechanical_and_action_interaction_not_neural_network_fit"
        ),
        "decision": (
            "stop_before_critic_actor_and_online_sac; use the deterministic "
            "behavior-profile library for an isolated causal-strength and "
            "response-delay dynamics audit before reconsidering learning"
        ),
    }
    output = REPORTS / "E0_GAZE_CAUSAL_LEARNING_STAGE_DIAGNOSTIC.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)
    print(
        json.dumps(
            {
                "level_1": stages["level_1_event_observability"]["status"],
                "level_2": stages[
                    "level_2_downstream_mechanical_consequence"
                ]["status"],
                "level_3": stages["level_3_action_interaction"]["status"],
                "level_4": stages["level_4_learner_fit"]["status"],
                "learner_eligible": learner_eligible,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
