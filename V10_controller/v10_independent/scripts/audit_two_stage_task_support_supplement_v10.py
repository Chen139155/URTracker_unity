"""Correct the two-stage response metric to task-directed patient support."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_two_stage_participation_decision_v10 import (  # noqa: E402
    ABILITIES,
    EVENT_ONSET_SECONDS,
    INITIAL_PHASES_RAD,
    LOW_RECRUITMENT_FRACTIONS,
    PROFILE_NAMES,
    RECOVERABLE_TRACKING_M,
    RESPONSE_CHECKPOINT_SECONDS,
)
from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_env.config import V10EnvConfig  # noqa: E402


SOURCE = ROOT / "reports" / "E1_TWO_STAGE_PARTICIPATION_DECISION_AUDIT.json"
OUTPUT = ROOT / "reports" / "E1_TWO_STAGE_TASK_SUPPORT_SUPPLEMENT.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source_hash = _sha256(SOURCE)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    source_pairs = {
        (
            pair["case_seed"],
            pair["low_recruitment_fraction"],
            pair["ability"],
            pair["initial_phase_rad"],
        ): pair
        for pair in source["pairs"]
    }
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(
        base,
        episode_seconds=6.0,
        gaze=replace(
            base.gaze,
            event_rates_per_minute=(0.0, 0.0, 0.0),
            event_duration_seconds_quantiles=(10.0, 12.0, 14.0),
            minimum_event_duration_seconds=10.0,
        ),
    )
    profiles = {
        profile.name: profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=EVENT_ONSET_SECONDS,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
    }
    zero_action = np.zeros(1, dtype=np.float32)
    rows = []
    for rho_index, low_fraction in enumerate(LOW_RECRUITMENT_FRACTIONS):
        for ability_index, ability in enumerate(ABILITIES):
            for phase_index, phase in enumerate(INITIAL_PHASES_RAD):
                case_seed = 20269201 + 100 * rho_index + 10 * ability_index + phase_index
                checkpoint = {}
                for profile_name in PROFILE_NAMES:
                    env = CandidateParticipationDynamicsEnv(
                        config,
                        profile=profiles[profile_name],
                        ability=ability,
                        low_participation_recruitment_fraction=low_fraction,
                        seed=case_seed,
                    )
                    _, info = env.reset(
                        seed=case_seed,
                        options={
                            "trajectory_period_seconds": 8.0,
                            "initial_phase_rad": phase,
                            "initial_joint_offset_rad": [0.01, -0.01],
                        },
                    )
                    while env.time_seconds < RESPONSE_CHECKPOINT_SECONDS:
                        _, _, terminated, truncated, info = env.step(zero_action)
                        if terminated or truncated:
                            env.close()
                            raise RuntimeError("task-support supplement replay failed")
                    checkpoint[profile_name] = {
                        "task_support_n": float(
                            info["patient_active_task_support_n"]
                        ),
                        "active_force_norm_n": float(
                            np.linalg.norm(info["patient_active_endpoint_force_n"])
                        ),
                        "tracking_error_m": float(
                            info["raw_observation"]["e_current_m"]
                        ),
                        "gaze_state": str(info["gaze_attention_state"]),
                        "engagement_level": float(info["engagement_level"]),
                    }
                    env.close()
                key = (case_seed, low_fraction, ability, phase)
                stored = source_pairs[key]
                recovery = checkpoint["single_lapse_then_recovery"]
                persistent = checkpoint[
                    "single_lapse_then_persistent_low"
                ]
                pair_recoverable = bool(
                    recovery["tracking_error_m"] <= RECOVERABLE_TRACKING_M
                    and persistent["tracking_error_m"] <= RECOVERABLE_TRACKING_M
                )
                support_difference = (
                    recovery["task_support_n"]
                    - persistent["task_support_n"]
                )
                rows.append(
                    {
                        "case_seed": case_seed,
                        "low_recruitment_fraction": low_fraction,
                        "ability": ability,
                        "initial_phase_rad": phase,
                        "pair_recoverable_at_second_checkpoint": pair_recoverable,
                        "recovery": recovery,
                        "persistent": persistent,
                        "recovery_minus_persistent_task_support_n": (
                            support_difference
                        ),
                        "mechanically_expressed_recovery": support_difference > 0.0,
                        "recovery_minus_persistent_best_delta_k": stored[
                            "recovery_minus_persistent_best_delta_k"
                        ],
                    }
                )

    recoverable = [row for row in rows if row["pair_recoverable_at_second_checkpoint"]]
    expressed = [row for row in recoverable if row["mechanically_expressed_recovery"]]
    directionally_correct = [
        row
        for row in expressed
        if row["recovery_minus_persistent_best_delta_k"] <= 0.0
    ]
    strict = [
        row
        for row in expressed
        if row["recovery_minus_persistent_best_delta_k"] < 0.0
    ]
    gates = {
        "declared_recovery_increases_task_support_in_every_recoverable_pair": (
            bool(recoverable) and len(expressed) == len(recoverable)
        ),
        "greater_task_support_never_selects_more_assistance": (
            bool(expressed) and len(directionally_correct) == len(expressed)
        ),
        "greater_task_support_strictly_reduces_assistance_in_at_least_one_pair": (
            bool(strict)
        ),
        "stored_action_report_unchanged": source_hash == _sha256(SOURCE),
    }
    report = {
        "scope": "two_stage_task_directed_patient_support_metric_correction",
        "project": "V10",
        "configuration_revision": source["configuration_revision"],
        "registration": "docs/V10_TWO_STAGE_TASK_SUPPORT_CORRECTION.md",
        "source_action_report": SOURCE.name,
        "source_sha256": source_hash,
        "second_stage_action_branches_rerun": False,
        "training_started": False,
        "pair_count": len(rows),
        "recoverable_pair_count": len(recoverable),
        "mechanically_expressed_recovery_count": len(expressed),
        "directionally_correct_action_count": len(directionally_correct),
        "strict_lower_assistance_count": len(strict),
        "mean_recovery_minus_persistent_task_support_n": float(
            np.mean(
                [row["recovery_minus_persistent_task_support_n"] for row in rows]
            )
        ),
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "two_stage_task_support_action_target_ready_for_learner_fit"
            if all(gates.values())
            else "stop_before_learning; declared recovery is not consistently "
            "expressed as useful task support and/or action direction"
        ),
        "rows": rows,
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(OUTPUT)
    print(
        json.dumps(
            {
                "recoverable_pair_count": len(recoverable),
                "mechanically_expressed_recovery_count": len(expressed),
                "directionally_correct_action_count": len(directionally_correct),
                "strict_lower_assistance_count": len(strict),
                "mean_task_support_difference_n": report[
                    "mean_recovery_minus_persistent_task_support_n"
                ],
                "gates": gates,
                "all_gates_passed": all(gates.values()),
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
