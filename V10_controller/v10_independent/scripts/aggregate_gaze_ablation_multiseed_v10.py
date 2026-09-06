"""Aggregate paired gaze-ablation results at the training-seed level."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = (
    "mean_error_m",
    "time_in_tolerance_fraction",
    "mean_robot_force_n",
    "median_patient_active_endpoint_force_n",
    "mean_delta_k",
    "action_saturation_fraction",
    "force_limit_fraction",
)


def _sac_scenario_means(report: dict[str, object]) -> dict[str, dict[str, float]]:
    rows = [row for row in report["rows"] if row["controller"] == "sac"]
    scenario_names = [item["name"] for item in report["scenario_contract"]]
    return {
        scenario: {
            metric: float(
                np.mean(
                    [
                        float(row[metric])
                        for row in rows
                        if row["scenario"] == scenario
                    ]
                )
            )
            for metric in METRICS
        }
        for scenario in scenario_names
    }


def _direction(values: list[float], tolerance: float = 1e-12) -> str:
    signs = {
        "positive" if value > tolerance else "negative"
        for value in values
        if abs(value) > tolerance
    }
    if not signs:
        return "all_zero"
    if len(signs) == 1:
        return next(iter(signs))
    return "mixed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair",
        action="append",
        nargs=3,
        metavar=("REPLICATION", "MULTIMODAL_EVALUATION", "MECHANICAL_EVALUATION"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    replications: list[dict[str, object]] = []
    scenario_contract = None
    evaluation_seeds = None
    for name, multimodal_path, mechanical_path in args.pair:
        multimodal = json.loads(Path(multimodal_path).read_text(encoding="utf-8"))
        mechanical = json.loads(Path(mechanical_path).read_text(encoding="utf-8"))
        if multimodal["seeds"] != mechanical["seeds"]:
            raise ValueError(f"{name}: evaluation seeds are not paired")
        if multimodal["scenario_contract"] != mechanical["scenario_contract"]:
            raise ValueError(f"{name}: scenario contracts differ")
        if scenario_contract is None:
            scenario_contract = multimodal["scenario_contract"]
            evaluation_seeds = multimodal["seeds"]
        elif scenario_contract != multimodal["scenario_contract"]:
            raise ValueError(f"{name}: scenario contract differs across replications")
        elif evaluation_seeds != multimodal["seeds"]:
            raise ValueError(f"{name}: evaluation seeds differ across replications")

        multimodal_means = _sac_scenario_means(multimodal)
        mechanical_means = _sac_scenario_means(mechanical)
        differences = {
            scenario: {
                metric: multimodal_means[scenario][metric]
                - mechanical_means[scenario][metric]
                for metric in METRICS
            }
            for scenario in multimodal_means
        }
        multimodal_contrast = (
            multimodal_means["ability_low"]["mean_delta_k"]
            - multimodal_means["engagement_low"]["mean_delta_k"]
        )
        mechanical_contrast = (
            mechanical_means["ability_low"]["mean_delta_k"]
            - mechanical_means["engagement_low"]["mean_delta_k"]
        )
        replications.append(
            {
                "replication": name,
                "multimodal": multimodal_means,
                "mechanical": mechanical_means,
                "difference_definition": "multimodal minus mechanical",
                "differences": differences,
                "low_ability_minus_low_engagement_action_contrast": {
                    "multimodal": multimodal_contrast,
                    "mechanical": mechanical_contrast,
                    "difference": multimodal_contrast - mechanical_contrast,
                },
                "validity": {
                    "no_numerical_failure": bool(
                        multimodal["validity"]["no_numerical_failure"]
                        and mechanical["validity"]["no_numerical_failure"]
                    ),
                    "no_force_limiting": all(
                        values["force_limit_fraction"] == 0.0
                        for profile in (multimodal_means, mechanical_means)
                        for values in profile.values()
                    ),
                },
            }
        )

    scenario_names = [item["name"] for item in scenario_contract]
    across_replications = {
        scenario: {
            metric: {
                "values": [
                    item["differences"][scenario][metric]
                    for item in replications
                ],
                "mean": float(
                    np.mean(
                        [
                            item["differences"][scenario][metric]
                            for item in replications
                        ]
                    )
                ),
                "direction": _direction(
                    [
                        item["differences"][scenario][metric]
                        for item in replications
                    ]
                ),
            }
            for metric in METRICS
        }
        for scenario in scenario_names
    }
    contrast_values = [
        item["low_ability_minus_low_engagement_action_contrast"]["difference"]
        for item in replications
    ]
    invalid = any(
        not item["validity"][key]
        for item in replications
        for key in ("no_numerical_failure", "no_force_limiting")
    )
    registered_directions = {
        "ability_low_error": across_replications["ability_low"]["mean_error_m"][
            "direction"
        ],
        "ability_low_tolerance": across_replications["ability_low"][
            "time_in_tolerance_fraction"
        ]["direction"],
        "ability_low_robot_force": across_replications["ability_low"][
            "mean_robot_force_n"
        ]["direction"],
        "ability_low_action_boundary": across_replications["ability_low"][
            "action_saturation_fraction"
        ]["direction"],
        "state_action_contrast": _direction(contrast_values),
    }
    mixed = "mixed" in registered_directions.values()
    if invalid:
        registered_outcome = "stop_invalid_replication"
    elif mixed and len(replications) == 3:
        registered_outcome = "mixed_run_exactly_r4_r5"
    elif mixed:
        registered_outcome = "mixed_after_five_requires_research_decision"
    else:
        registered_outcome = "coherent_direction_requires_substantive_review"

    report = {
        "scope": "training_seed_level_gaze_ablation_diagnostic_not_clinical_evidence",
        "independent_unit": "paired_training_replication",
        "nested_evaluation_unit": "complete_seeded_episode_aggregated_within_replication",
        "difference_definition": "multimodal minus mechanical",
        "evaluation_seeds": evaluation_seeds,
        "scenario_contract": scenario_contract,
        "replications": replications,
        "across_replications": across_replications,
        "state_action_contrast_across_replications": {
            "values": contrast_values,
            "mean": float(np.mean(contrast_values)),
            "direction": _direction(contrast_values),
        },
        "registered_direction_summary": registered_directions,
        "registered_outcome": registered_outcome,
        "decision_note": (
            "No control sample or nested evaluation episode is treated as an "
            "independent training replication, and no post-hoc pass threshold "
            "is introduced."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
