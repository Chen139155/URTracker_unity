"""Summarize matched multimodal-versus-mechanical policy outcomes."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multimodal-evaluation", type=Path, required=True)
    parser.add_argument("--mechanical-evaluation", type=Path, required=True)
    parser.add_argument("--separability-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    multimodal = json.loads(
        args.multimodal_evaluation.read_text(encoding="utf-8")
    )
    mechanical = json.loads(
        args.mechanical_evaluation.read_text(encoding="utf-8")
    )
    separability = json.loads(
        args.separability_audit.read_text(encoding="utf-8")
    )
    if multimodal["seeds"] != mechanical["seeds"]:
        raise ValueError("ablation evaluations use different seeds")
    if multimodal["scenario_contract"] != mechanical["scenario_contract"]:
        raise ValueError("ablation evaluations use different scenarios")

    multimodal_rows = {
        (row["scenario"], int(row["seed"])): row
        for row in multimodal["rows"]
        if row["controller"] == "sac"
    }
    mechanical_rows = {
        (row["scenario"], int(row["seed"])): row
        for row in mechanical["rows"]
        if row["controller"] == "sac"
    }
    if multimodal_rows.keys() != mechanical_rows.keys():
        raise ValueError("ablation evaluations do not contain matched rows")

    by_scenario: dict[str, dict[str, object]] = {}
    scenario_names = [
        scenario["name"] for scenario in multimodal["scenario_contract"]
    ]
    for scenario in scenario_names:
        seeds = multimodal["seeds"]
        differences = {
            metric: [
                float(multimodal_rows[(scenario, seed)][metric])
                - float(mechanical_rows[(scenario, seed)][metric])
                for seed in seeds
            ]
            for metric in METRICS
        }
        by_scenario[scenario] = {
            "difference_definition": "multimodal minus mechanical",
            "mean_difference": {
                metric: float(np.mean(values))
                for metric, values in differences.items()
            },
            "paired_seed_differences": differences,
        }

    report = {
        "scope": "matched_gaze_observation_ablation_not_clinical_evidence",
        "difference_definition": "multimodal minus mechanical",
        "seeds": multimodal["seeds"],
        "scenario_contract": multimodal["scenario_contract"],
        "physics_invariance_required": True,
        "by_scenario": by_scenario,
        "separability": {
            "mechanical_only": separability["results"]["mechanical_only"],
            "gaze_history_only": separability["results"][
                "gaze_history_only"
            ],
            "mechanical_plus_gaze_history": separability["results"][
                "mechanical_plus_gaze_history"
            ],
        },
        "interpretation": (
            "The current single-seed training comparison does not establish "
            "a physical assistance benefit from gaze-history access."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
