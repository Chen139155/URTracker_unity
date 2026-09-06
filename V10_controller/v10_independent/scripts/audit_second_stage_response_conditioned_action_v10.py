"""Evaluate whether response-conditioned second actions add return value."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_participation_profile_action_interaction_v10 import (  # noqa: E402
    _scheduled_outcome,
)
from audit_two_stage_participation_decision_v10 import (  # noqa: E402
    ABILITIES,
    EVENT_ONSET_SECONDS,
    INITIAL_PHASES_RAD,
    LOW_RECRUITMENT_FRACTIONS,
    PROFILE_NAMES,
    RESPONSE_CHECKPOINT_SECONDS,
    SECOND_ACTION_SECONDS,
    SECOND_FOLLOWUP_SECONDS,
)
from v10_candidates.participation_dynamics import (  # noqa: E402
    CandidateParticipationDynamicsEnv,
)
from v10_candidates.participation_profiles import (  # noqa: E402
    build_behavior_archetypes,
)
from v10_env.config import V10EnvConfig  # noqa: E402


SOURCE = ROOT / "reports" / "E1_SECOND_STAGE_OBSERVABILITY_AUDIT.json"
OUTPUT = ROOT / "reports" / "E1_SECOND_STAGE_RESPONSE_CONDITIONED_ACTION_AUDIT.json"
COMPARISON_RANGE_M = 0.050


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(np.min(array)),
        "median": float(np.median(array)),
        "mean": float(np.mean(array)),
        "maximum": float(np.max(array)),
    }


def main() -> None:
    source_hash = _sha256(SOURCE)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    comparable_rows = [
        row for row in source["rows"] if row["comparable_under_50mm"]
    ]
    comparable_keys = {
        (
            row["case_seed"],
            row["low_recruitment_fraction"],
            row["ability"],
            row["initial_phase_rad"],
        )
        for row in comparable_rows
    }
    protected_paths = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_patient": ROOT / "src" / "v10_env" / "patient.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
        "observation_contract": (
            ROOT / "src" / "v10_bridge" / "observation_contract.py"
        ),
    }
    hashes_before = {name: _sha256(path) for name, path in protected_paths.items()}
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(base, episode_seconds=6.0)
    profiles = {
        profile.name: profile
        for profile in build_behavior_archetypes(
            lapse_onset_seconds=EVENT_ONSET_SECONDS,
            recover_after_seconds=1.0,
            recurrent_gap_seconds=1.5,
            motor_expression_delay_seconds=0.08,
        )
    }
    prototype = CandidateParticipationDynamicsEnv(
        config,
        profile=profiles[PROFILE_NAMES[0]],
        ability=0.8,
        low_participation_recruitment_fraction=0.5,
        seed=20269201,
    )
    residual_grid = np.asarray(
        prototype.action_contract.calibration_residual_grid, dtype=np.float64
    )
    actions = [
        prototype.action_contract.residual_to_normalized([residual]).astype(
            np.float32
        )
        for residual in residual_grid
    ]
    prototype.close()
    action_steps = int(round(SECOND_ACTION_SECONDS / config.outer_dt))
    followup_steps = int(round(SECOND_FOLLOWUP_SECONDS / config.outer_dt))
    zero_action = np.zeros(1, dtype=np.float32)
    rows = []
    all_outcomes = []

    for rho_index, low_fraction in enumerate(LOW_RECRUITMENT_FRACTIONS):
        for ability_index, ability in enumerate(ABILITIES):
            for phase_index, phase in enumerate(INITIAL_PHASES_RAD):
                case_seed = 20269201 + 100 * rho_index + 10 * ability_index + phase_index
                key = (case_seed, low_fraction, ability, phase)
                if key not in comparable_keys:
                    continue
                branches = {}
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
                    while env.time_seconds < RESPONSE_CHECKPOINT_SECONDS - 1e-12:
                        _, _, terminated, truncated, info = env.step(zero_action)
                        if terminated or truncated:
                            env.close()
                            raise RuntimeError("second-stage first phase failed")
                    outcomes = [
                        _scheduled_outcome(
                            env,
                            action,
                            action_steps=action_steps,
                            followup_steps=followup_steps,
                        )
                        for action in actions
                    ]
                    all_outcomes.extend(outcomes)
                    returns = np.asarray(
                        [outcome["discounted_return"] for outcome in outcomes],
                        dtype=np.float64,
                    )
                    best_index = int(np.argmax(returns))
                    feasible_indices = [
                        index
                        for index, outcome in enumerate(outcomes)
                        if outcome["maximum_tracking_error_m"] <= COMPARISON_RANGE_M
                    ]
                    branches[profile_name] = {
                        "checkpoint_tracking_error_m": float(
                            info["raw_observation"]["e_current_m"]
                        ),
                        "returns": returns,
                        "best_index": best_index,
                        "best_delta_k": float(residual_grid[best_index]),
                        "best_at_boundary": best_index in {0, len(actions) - 1},
                        "has_comparison_range_action": bool(feasible_indices),
                        "comparison_range_delta_k": [
                            float(residual_grid[index]) for index in feasible_indices
                        ],
                        "best_outcome": outcomes[best_index],
                        "outcomes": [
                            {"delta_k": float(delta), **outcome}
                            for delta, outcome in zip(residual_grid, outcomes)
                        ],
                    }
                    env.close()

                recovery = branches["single_lapse_then_recovery"]
                persistent = branches["single_lapse_then_persistent_low"]
                recovery_returns = recovery.pop("returns")
                persistent_returns = persistent.pop("returns")
                separate_value = 0.5 * (
                    float(np.max(recovery_returns))
                    + float(np.max(persistent_returns))
                )
                shared_returns = 0.5 * (recovery_returns + persistent_returns)
                shared_index = int(np.argmax(shared_returns))
                shared_value = float(shared_returns[shared_index])
                rows.append(
                    {
                        "case_seed": case_seed,
                        "low_recruitment_fraction": low_fraction,
                        "ability": ability,
                        "initial_phase_rad": phase,
                        "comparable_under_50mm": True,
                        "recovery": recovery,
                        "persistent": persistent,
                        "best_actions_differ": (
                            recovery["best_index"] != persistent["best_index"]
                        ),
                        "recovery_minus_persistent_best_delta_k": (
                            recovery["best_delta_k"] - persistent["best_delta_k"]
                        ),
                        "best_shared_delta_k": float(residual_grid[shared_index]),
                        "separate_response_conditioned_value": separate_value,
                        "best_shared_action_value": shared_value,
                        "response_conditioned_value_gain": (
                            separate_value - shared_value
                        ),
                    }
                )

    value_gains = [row["response_conditioned_value_gain"] for row in rows]
    different_rows = [row for row in rows if row["best_actions_differ"]]
    strict_value_rows = [row for row in rows if row["response_conditioned_value_gain"] > 1e-9]
    boundary_fraction = float(
        np.mean(
            [
                row[branch]["best_at_boundary"]
                for row in rows
                for branch in ("recovery", "persistent")
            ]
        )
    )
    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    gates = {
        "every_branch_has_comparison_range_action": all(
            row[branch]["has_comparison_range_action"]
            for row in rows
            for branch in ("recovery", "persistent")
        ),
        "at_least_one_pair_selects_different_best_actions": bool(different_rows),
        "at_least_one_pair_has_strict_response_conditioned_value": bool(
            strict_value_rows
        ),
        "comparable_best_actions_not_all_at_boundary": boundary_fraction < 1.0,
        "no_numerical_failure": not any(
            outcome["numerical_failure"] for outcome in all_outcomes
        ),
        "no_robot_force_limit": not any(
            outcome["robot_force_limited"] for outcome in all_outcomes
        ),
        "source_report_unchanged": source_hash == _sha256(SOURCE),
        "default_files_unchanged_during_audit": hashes_before == hashes_after,
    }
    by_ability = {}
    for ability in ABILITIES:
        subset = [row for row in rows if math.isclose(row["ability"], ability)]
        by_ability[str(ability)] = {
            "pair_count": len(subset),
            "different_best_action_count": sum(
                row["best_actions_differ"] for row in subset
            ),
            "mean_response_conditioned_value_gain": float(
                np.mean([row["response_conditioned_value_gain"] for row in subset])
            ),
            "mean_recovery_best_delta_k": float(
                np.mean([row["recovery"]["best_delta_k"] for row in subset])
            ),
            "mean_persistent_best_delta_k": float(
                np.mean([row["persistent"]["best_delta_k"] for row in subset])
            ),
        }
    report = {
        "scope": "second_stage_response_conditioned_action_value_audit",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": (
            "docs/V10_SECOND_STAGE_RESPONSE_CONDITIONED_ACTION_AUDIT_CONTRACT.md"
        ),
        "source_report": SOURCE.name,
        "source_sha256": source_hash,
        "training_started": False,
        "critic_started": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "legacy_active_patient_support_used_in_reward": False,
        "residual_grid": residual_grid.tolist(),
        "action_seconds": SECOND_ACTION_SECONDS,
        "followup_seconds": SECOND_FOLLOWUP_SECONDS,
        "pair_count": len(rows),
        "different_best_action_pair_count": len(different_rows),
        "strict_response_conditioned_value_pair_count": len(strict_value_rows),
        "response_conditioned_value_gain_summary": _summary(value_gains),
        "best_action_boundary_fraction": boundary_fraction,
        "by_ability": by_ability,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "response-conditioned action targets exist; design held-out learner "
            "fit without changing reward or action range"
            if all(gates.values())
            else "stop before critic, actor, replay supplementation, and online SAC"
        ),
        "rows": rows,
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(OUTPUT)
    print(
        json.dumps(
            {
                "pair_count": report["pair_count"],
                "different_best_action_pair_count": len(different_rows),
                "strict_response_conditioned_value_pair_count": len(
                    strict_value_rows
                ),
                "response_conditioned_value_gain_summary": report[
                    "response_conditioned_value_gain_summary"
                ],
                "best_action_boundary_fraction": boundary_fraction,
                "by_ability": by_ability,
                "gates": gates,
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

