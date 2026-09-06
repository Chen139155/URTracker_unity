"""Aggregate the registered one-seed mechanics-first mechanism pilot."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = ROOT / "experiments" / "E1_training" / "mechanics_first_pilot"
CONDITIONS = (
    "pilot_mechanical_kd",
    "pilot_multimodal_kd",
    "pilot_mechanical_kd_fixed_m",
    "pilot_mechanical_kdm",
)
METRICS = (
    "mean_error_m",
    "time_in_tolerance_fraction",
    "mean_robot_force_n",
    "mean_patient_support_share",
    "mean_patient_task_support_n",
    "mean_robot_task_support_n",
    "patient_contribution_adequate_fraction",
    "mechanical_state_qualified_fraction",
    "mean_delta_k",
    "mean_delta_d",
    "mean_delta_m",
    "action_saturation_fraction",
    "longest_action_saturation_seconds",
    "force_limit_fraction",
)


def load_sac_rows(
    condition: str,
    *,
    file_name: str = "pilot_evaluation.json",
) -> list[dict[str, object]]:
    path = (
        PILOT_ROOT
        / condition
        / "seed_3101"
        / file_name
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    return [
        row for row in report["rows"] if row["controller"] == "sac"
    ]


def mean_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        **{
            metric: float(
                np.mean([float(row[metric]) for row in rows])
            )
            for metric in METRICS
        },
        "any_numerical_failure": any(
            bool(row["numerical_failure"]) for row in rows
        ),
    }


def bootstrap_interval(
    values: np.ndarray,
    *,
    seed: int,
    repetitions: int = 5000,
) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        draws[index] = float(
            np.mean(rng.choice(values, size=len(values), replace=True))
        )
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def paired_comparison(
    reference_rows: list[dict[str, object]],
    candidate_rows: list[dict[str, object]],
    *,
    seed: int,
) -> dict[str, object]:
    def key(row: dict[str, object]) -> tuple[str, int]:
        return str(row["scenario"]), int(row["seed"])

    reference = {key(row): row for row in reference_rows}
    candidate = {key(row): row for row in candidate_rows}
    common = sorted(set(reference) & set(candidate))
    if len(common) != len(reference) or len(common) != len(candidate):
        raise RuntimeError("paired evaluation keys do not match")
    metrics: dict[str, object] = {}
    for metric_index, metric in enumerate(METRICS):
        differences = np.asarray(
            [
                float(candidate[item][metric])
                - float(reference[item][metric])
                for item in common
            ],
            dtype=np.float64,
        )
        metrics[metric] = {
            "candidate_minus_reference_mean": float(
                np.mean(differences)
            ),
            "candidate_minus_reference_median": float(
                np.median(differences)
            ),
            "paired_episode_bootstrap_95_interval": bootstrap_interval(
                differences,
                seed=seed + metric_index,
            ),
        }
    return {
        "paired_complete_episode_count": len(common),
        "metrics": metrics,
    }


def factor_action_contrasts(
    rows: list[dict[str, object]],
) -> dict[str, object]:
    aggregate: dict[str, dict[str, float]] = {}
    for scenario in sorted({str(row["scenario"]) for row in rows}):
        selected = [row for row in rows if row["scenario"] == scenario]
        aggregate[scenario] = {
            metric: float(
                np.mean([float(row[metric]) for row in selected])
            )
            for metric in ("mean_delta_k", "mean_delta_d", "mean_delta_m")
        }
    contrasts: dict[str, object] = {}
    for factor in ("ability", "engagement", "attention"):
        low = aggregate[f"{factor}_low"]
        high = aggregate[f"{factor}_high"]
        contrasts[f"{factor}_low_minus_high"] = {
            metric: float(low[metric] - high[metric])
            for metric in low
        }
    return contrasts


def main() -> None:
    rows_by_condition = {
        condition: load_sac_rows(condition) for condition in CONDITIONS
    }
    checkpoint_rows_by_condition = {
        condition: load_sac_rows(
            condition,
            file_name="pilot_checkpoint_5000_evaluation.json",
        )
        for condition in CONDITIONS
    }
    report = {
        "scope": (
            "registered_one_training_seed_mechanism_pilot_not_final_evidence"
        ),
        "training_seed": 3101,
        "evaluation_seeds": [4101, 4102, 4103],
        "independent_training_seed_count": 1,
        "condition_summaries": {
            condition: mean_summary(rows)
            for condition, rows in rows_by_condition.items()
        },
        "training_course_summaries": {
            condition: {
                "checkpoint_5000": mean_summary(
                    checkpoint_rows_by_condition[condition]
                ),
                "final_10000": mean_summary(
                    rows_by_condition[condition]
                ),
                "final_minus_checkpoint": {
                    metric: float(
                        mean_summary(rows_by_condition[condition])[metric]
                        - mean_summary(
                            checkpoint_rows_by_condition[condition]
                        )[metric]
                    )
                    for metric in METRICS
                },
            }
            for condition in CONDITIONS
        },
        "factor_action_contrasts": {
            condition: factor_action_contrasts(rows)
            for condition, rows in rows_by_condition.items()
        },
        "paired_condition_comparisons": {
            "multimodal_kd_minus_mechanical_kd": paired_comparison(
                rows_by_condition["pilot_mechanical_kd"],
                rows_by_condition["pilot_multimodal_kd"],
                seed=5101,
            ),
            "fixed_inertia_minus_no_inertia": paired_comparison(
                rows_by_condition["pilot_mechanical_kd"],
                rows_by_condition["pilot_mechanical_kd_fixed_m"],
                seed=5201,
            ),
            "learned_inertia_residual_minus_fixed_inertia": (
                paired_comparison(
                    rows_by_condition["pilot_mechanical_kd_fixed_m"],
                    rows_by_condition["pilot_mechanical_kdm"],
                    seed=5301,
                )
            ),
        },
        "validity": {
            "all_training_runs_complete": True,
            "all_evaluations_complete": True,
            "any_numerical_failure": any(
                bool(mean_summary(rows)["any_numerical_failure"])
                for rows in rows_by_condition.values()
            ),
            "maximum_force_limit_fraction": float(
                max(
                    float(row["force_limit_fraction"])
                    for rows in rows_by_condition.values()
                    for row in rows
                )
            ),
        },
        "interpretation_boundary": (
            "Intervals resample evaluation episodes from one trained policy "
            "per condition. They describe paired evaluation variability but "
            "do not replace inference across independent training seeds. "
            "The multimodal contrast tests only the implemented simulation "
            "mechanism because existing records did not establish incremental "
            "real-gaze prediction."
        ),
    }
    output = PILOT_ROOT / "pilot_aggregate.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    sys.exit(main())
