from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v10_env.config import V10EnvConfig
from v10_bridge.versions import CONFIGURATION_REVISION
from v10_policy.replay_testbench import (
    BEHAVIOR_PROFILE_NAMES,
    JOINT_STATE_NAMES,
    collect_replay_testbench,
    enumerate_replay_scenarios,
)


def _build_split(
    *,
    config: V10EnvConfig,
    config_path: Path,
    split: str,
    groups: tuple[int, ...],
    periods: tuple[float, ...],
    gaze_trials: set[int],
    destination: Path,
) -> dict[str, object]:
    scenarios = enumerate_replay_scenarios(
        group_ids=groups,
        periods_seconds=periods,
        seed_namespace=20260804 if split == "train" else 20260805,
    )
    dataset = collect_replay_testbench(
        config,
        scenarios,
        split_name=split,
        allowed_gaze_trials=gaze_trials,
        config_path=config_path,
    )
    artifacts = dataset.save(destination)
    profile_codes = dataset.arrays["behavior_profile_codes"]
    profile_summary = {}
    for code, name in enumerate(BEHAVIOR_PROFILE_NAMES):
        selected = profile_codes == code
        profile_summary[name] = {
            "transition_count": int(selected.sum()),
            "low_participation_fraction": float(
                dataset.arrays["participation_low"][selected].mean()
            ),
            "challenge_recovery_observed": bool(
                dataset.arrays["challenge_recovery_occurred"][selected].any()
            ),
        }
    weighted_joint_state_share = {}
    for code, name in enumerate(JOINT_STATE_NAMES):
        selected = dataset.arrays["joint_state_codes"] == code
        weighted_joint_state_share[name] = float(
            dataset.arrays["sampling_weights"][selected].sum()
            / dataset.arrays["sampling_weights"].sum()
        )
    return {
        "scenario_count": len(scenarios),
        "artifacts": artifacts,
        "validation": dataset.validate(),
        "profile_summary": profile_summary,
        "weighted_joint_state_share": weighted_joint_state_share,
        "gaze_trials_used": sorted(
            set(
                int(value)
                for value in dataset.arrays[
                    "episode_gaze_source_sequence_indices"
                ]
            )
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "v10_default.yaml")
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = V10EnvConfig.from_yaml(config_path)
    output_dir = ROOT / "reports"
    if args.smoke:
        from dataclasses import replace

        config = replace(config, episode_seconds=1.0)
        train_groups = (1,)
        validation_groups = (101,)
        suffix = "SMOKE"
    else:
        train_groups = (1, 2)
        validation_groups = (101,)
        suffix = "FULL"

    train = _build_split(
        config=config,
        config_path=config_path,
        split="train",
        groups=train_groups,
        periods=(8.0, 11.0),
        gaze_trials=set(range(48)),
        destination=output_dir / f"E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_{suffix}.npz",
    )
    validation = _build_split(
        config=config,
        config_path=config_path,
        split="validation",
        groups=validation_groups,
        periods=(9.5,),
        gaze_trials=set(range(48, 64)),
        destination=output_dir / f"E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_{suffix}.npz",
    )
    train_trials = set(train["gaze_trials_used"])
    validation_trials = set(validation["gaze_trials_used"])
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "scope": "behavior_tree_patient_full_transition_replay_testbench",
        "training_started": False,
        "smoke": bool(args.smoke),
        "train": train,
        "validation": validation,
        "gates": {
            "train_and_validation_gaze_trials_disjoint": not bool(
                train_trials & validation_trials
            ),
            "all_train_joint_states_present": all(
                count > 0
                for count in train["validation"]["joint_state_counts"].values()
            ),
            "all_validation_joint_states_present": all(
                count > 0
                for count in validation["validation"]["joint_state_counts"].values()
            ),
            "no_numerical_failure": (
                train["validation"]["numerical_failure_count"] == 0
                and validation["validation"]["numerical_failure_count"] == 0
            ),
            "episode_continuity_passed": (
                train["validation"]["continuity_failures"] == 0
                and validation["validation"]["continuity_failures"] == 0
            ),
            "action_boundaries_present_but_not_dominant": (
                0.0 < train["validation"]["action_boundary_fraction"] < 0.25
            ),
            "all_behavior_profiles_present": all(
                summary["transition_count"] > 0
                for summary in train["profile_summary"].values()
            ),
            "stable_profiles_are_semantically_exact": (
                train["profile_summary"]["stable_high_participation"]
                ["low_participation_fraction"] == 0.0
                and train["profile_summary"]["stable_low_participation"]
                ["low_participation_fraction"] == 1.0
            ),
            "scheduled_profiles_express_low_intervals": all(
                0.0 < train["profile_summary"][name]
                ["low_participation_fraction"] < 1.0
                for name in (
                    "single_lapse_then_recovery",
                    "single_lapse_then_persistent_low",
                    "recurrent_lapse_and_recovery",
                )
            ),
            "challenge_responsive_recovery_observed": (
                train["profile_summary"]["challenge_responsive_recovery"]
                ["challenge_recovery_observed"]
            ),
            "high_participation_abnormal_gaze_is_low_weight_stress_case": (
                abs(
                    train["weighted_joint_state_share"]
                    ["high_participation_abnormal_gaze"]
                    - 0.05
                ) < 1e-6
            ),
            "commanded_action_range_complete": (
                train["validation"]["commanded_action_min"] <= -0.999
                and train["validation"]["commanded_action_max"] >= 0.999
            ),
        },
    }
    report["all_gates_passed"] = all(report["gates"].values())
    report_path = output_dir / f"E1_BEHAVIOR_PATIENT_REPLAY_TESTBENCH_{suffix}.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(json.dumps({"report": str(report_path), **report}, indent=2))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
