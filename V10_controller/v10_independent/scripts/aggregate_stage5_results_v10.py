"""Aggregate registered Stage 5 evaluations at the trained-policy-seed level."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_policy.paired_analysis import paired_bootstrap_estimate


SCALAR_METRICS = (
    "mean_error_m",
    "time_in_tolerance_fraction",
    "mean_robot_force_n",
    "mean_robot_inertia_force_n",
    "robot_force_impulse_n_s",
    "positive_robot_work_j",
    "mean_delta_k",
    "mean_delta_d",
    "mean_delta_m",
    "action_saturation_fraction",
    "longest_action_saturation_seconds",
    "force_limit_fraction",
)


def _mean_rows(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    materialized = list(rows)
    if not materialized:
        raise ValueError("cannot average an empty row set")
    return {
        metric: float(np.mean([float(row[metric]) for row in materialized]))
        for metric in SCALAR_METRICS
    }


def _paired_metrics(
    reference_by_seed: dict[int, dict[str, float]],
    candidate_by_seed: dict[int, dict[str, float]],
    *,
    resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if set(reference_by_seed) != set(candidate_by_seed):
        raise ValueError("paired comparisons require identical training seeds")
    seeds = sorted(reference_by_seed)
    if len(seeds) < 2:
        raise ValueError("at least two trained-policy seeds are required")
    estimates: dict[str, Any] = {}
    for metric_index, metric in enumerate(SCALAR_METRICS):
        estimates[metric] = paired_bootstrap_estimate(
            [reference_by_seed[seed][metric] for seed in seeds],
            [candidate_by_seed[seed][metric] for seed in seeds],
            resamples=resamples,
            seed=bootstrap_seed + metric_index,
        ).to_dict()
    return {
        "statistical_unit": (
            "trained policy seed after averaging five matched evaluation "
            "episodes within each scenario and weighting scenarios equally"
        ),
        "paired_training_seeds": seeds,
        "estimates": estimates,
        "decision_policy": (
            "descriptive paired estimates; no binary promotion because no "
            "tracking non-inferiority margin was registered"
        ),
        "mean_pareto_direction": {
            "tracking_not_lower": (
                estimates["time_in_tolerance_fraction"]["mean_difference"]
                >= 0.0
            ),
            "robot_force_not_higher": (
                estimates["mean_robot_force_n"]["mean_difference"] <= 0.0
            ),
        },
    }


def _model_paths(
    stage_directory: Path,
    condition: str,
    seed: int,
) -> tuple[Path, Path]:
    directory = stage_directory / condition / f"seed_{seed}"
    name = f"v10_{condition}_seed{seed}"
    return directory / f"{name}.zip", directory / "stage5_evaluation.json"


def _format_interval(estimate: dict[str, Any], scale: float = 1.0) -> str:
    mean = scale * float(estimate["mean_difference"])
    lower = scale * float(estimate["interval_lower"])
    upper = scale * float(estimate["interval_upper"])
    return f"{mean:.4g} [{lower:.4g}, {upper:.4g}]"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# V10 Stage 5 Registered Evaluation",
        "",
        "## Completion and validity",
        "",
        f"- Trained policies found: {report['completion']['models_found']}/20.",
        (
            "- Evaluation reports found: "
            f"{report['completion']['evaluations_found']}/20."
        ),
        (
            "- Diagnostic checkpoint reports found: "
            f"{report['completion']['diagnostic_evaluations_found']}/20."
        ),
        (
            "- Numerical failures: "
            f"{report['validity']['numerical_failure_episode_count']} episodes."
        ),
        (
            "- Episodes with force limiting: "
            f"{report['validity']['force_limited_episode_count']}."
        ),
        (
            "- Statistical unit for registered contrasts: one independently "
            "trained policy seed after averaging the five matched evaluation "
            "episodes within each scenario and then weighting the seven "
            "scenarios equally."
        ),
        "",
        "## Final frozen-SAC outcomes",
        "",
        "| Condition | Time in tolerance (%) | Mean error (mm) | "
        "Mean robot force (N) | Mean inertia-force component (N) | "
        "Mean K/D/M residual | Saturation time (%) |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for item in report["condition_summaries"]:
        metric = item["sac_metrics"]
        lines.append(
            "| "
            f"{item['condition']} | "
            f"{100.0 * metric['time_in_tolerance_fraction']:.3f} | "
            f"{1000.0 * metric['mean_error_m']:.3f} | "
            f"{metric['mean_robot_force_n']:.4f} | "
            f"{metric['mean_robot_inertia_force_n']:.4f} | "
            f"{metric['mean_delta_k']:.4f} / "
            f"{metric['mean_delta_d']:.4f} / "
            f"{metric['mean_delta_m']:.4f} | "
            f"{100.0 * metric['action_saturation_fraction']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Frozen SAC relative to controller baselines",
            "",
            (
                "Values are SAC minus baseline. Independently trained policy "
                "seeds are the paired units after matched-episode averaging."
            ),
            "",
            "| Condition | Baseline | Time in tolerance "
            "(percentage points) | Mean robot force (N) | Mean error (mm) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for item in report["controller_comparisons"]:
        estimates = item["comparison"]["estimates"]
        lines.append(
            "| "
            f"{item['condition']} | {item['reference_controller']} | "
            f"{_format_interval(estimates['time_in_tolerance_fraction'], 100.0)} | "
            f"{_format_interval(estimates['mean_robot_force_n'])} | "
            f"{_format_interval(estimates['mean_error_m'], 1000.0)} |"
        )

    lines.extend(
        [
            "",
            "## Action-boundary direction",
            "",
            "| Condition | Any boundary (%) | Longest run (s) | "
            "Lower K/D/M (%) | Upper K/D/M (%) |",
            "| --- | ---: | ---: | --- | --- |",
        ]
    )
    for item in report["condition_summaries"]:
        metric = item["sac_metrics"]
        lower = item["mean_lower_boundary_fraction"]
        upper = item["mean_upper_boundary_fraction"]
        lines.append(
            "| "
            f"{item['condition']} | "
            f"{100.0 * metric['action_saturation_fraction']:.3f} | "
            f"{metric['longest_action_saturation_seconds']:.3f} | "
            f"{100.0 * lower.get('delta_k', 0.0):.3f} / "
            f"{100.0 * lower.get('delta_d', 0.0):.3f} / "
            f"{100.0 * lower.get('delta_m', 0.0):.3f} | "
            f"{100.0 * upper.get('delta_k', 0.0):.3f} / "
            f"{100.0 * upper.get('delta_d', 0.0):.3f} / "
            f"{100.0 * upper.get('delta_m', 0.0):.3f} |"
        )

    lines.extend(
        [
        "",
        "## Registered contrasts",
        "",
        (
            "Values are candidate minus reference, followed by the paired 95% "
            "bootstrap interval across the five training seeds. No pass/fail "
            "claim is made because no tracking non-inferiority margin was "
            "registered."
        ),
        "",
        "| Contrast | Time in tolerance (percentage points) | "
        "Mean robot force (N) | Mean error (mm) | "
        "Saturation time (percentage points) |",
        "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for contrast in report["registered_contrasts"]:
        estimates = contrast["all_scenarios"]["estimates"]
        lines.append(
            "| "
            f"{contrast['name']} | "
            f"{_format_interval(estimates['time_in_tolerance_fraction'], 100.0)} | "
            f"{_format_interval(estimates['mean_robot_force_n'])} | "
            f"{_format_interval(estimates['mean_error_m'], 1000.0)} | "
            f"{_format_interval(estimates['action_saturation_fraction'], 100.0)} |"
        )

    inertia = next(
        item
        for item in report["registered_contrasts"]
        if item["name"] == "inertia_action"
    )["all_scenarios"]["estimates"]
    lines.extend(
        [
            "",
            "### Inertia-action contrast details",
            "",
            "| Metric | K/D/M minus K/D estimate [95% interval] |",
            "| --- | ---: |",
            "| Mean inertia-force component (N) | "
            f"{_format_interval(inertia['mean_robot_inertia_force_n'])} |",
            "| Mean M residual | "
            f"{_format_interval(inertia['mean_delta_m'])} |",
            "",
            "## Factor response of frozen SAC policies",
            "",
            (
                "Each entry compares the named factor level with the common "
                "reference scenario within the same trained policy seed."
            ),
            "",
            "| Condition | Scenario minus reference | Time in tolerance "
            "(percentage points) | Mean robot force (N) | Mean K residual |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for item in report["factor_responses"]:
        estimates = item["comparison"]["estimates"]
        lines.append(
            "| "
            f"{item['condition']} | {item['scenario']} | "
            f"{_format_interval(estimates['time_in_tolerance_fraction'], 100.0)} | "
            f"{_format_interval(estimates['mean_robot_force_n'])} | "
            f"{_format_interval(estimates['mean_delta_k'])} |"
        )
    lines.extend(
        [
            "",
            "## Training-course diagnostic",
            "",
            (
                "The registered 5000-step checkpoint is compared with the "
                "10000-step endpoint using the same scenarios and seeds. "
                "These diagnostics do not replace the final endpoint."
            ),
            "",
            "| Condition | 10k minus 5k time in tolerance "
            "(percentage points) | Mean robot force (N) | Mean error (mm) | "
            "Saturation time (percentage points) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in report["training_course_diagnostics"]:
        estimates = item["comparison"]["estimates"]
        lines.append(
            "| "
            f"{item['condition']} | "
            f"{_format_interval(estimates['time_in_tolerance_fraction'], 100.0)} | "
            f"{_format_interval(estimates['mean_robot_force_n'])} | "
            f"{_format_interval(estimates['mean_error_m'], 1000.0)} | "
            f"{_format_interval(estimates['action_saturation_fraction'], 100.0)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            (
                "This report describes the registered finite-budget simulation "
                "experiment. Residual changes are interpreted together with "
                "tracking and executed robot-force outcomes; they are not used "
                "alone as evidence of assist-as-needed behavior."
            ),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "E1_training"
            / "stage5"
            / "experiment_manifest.json"
        ),
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument(
        "--output-json",
        default="stage5_aggregate_results.json",
    )
    parser.add_argument(
        "--output-markdown",
        default="stage5_aggregate_results.md",
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stage_directory = args.manifest.parent
    training_seeds = [int(seed) for seed in manifest["training"]["training_seeds"]]
    expected_eval_seeds = {
        int(seed) for seed in manifest["evaluation"]["evaluation_seeds"]
    }
    conditions = list(manifest["conditions"])

    reports: dict[tuple[str, int], dict[str, Any]] = {}
    models_found = 0
    evaluations_found = 0
    diagnostic_evaluations_found = 0
    all_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    metadata_versions: set[tuple[str, str]] = set()
    for condition in conditions:
        for seed in training_seeds:
            model_path, evaluation_path = _model_paths(
                stage_directory, condition, seed
            )
            models_found += int(model_path.exists())
            evaluations_found += int(evaluation_path.exists())
            if not model_path.exists() or not evaluation_path.exists():
                raise FileNotFoundError(
                    f"incomplete Stage 5 output for {condition}, seed {seed}"
                )
            payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
            if set(int(item) for item in payload["seeds"]) != expected_eval_seeds:
                raise ValueError(
                    f"evaluation seed mismatch for {condition}, seed {seed}"
                )
            versions = payload["model_metadata"]
            metadata_versions.add(
                (
                    versions["observation_contract_version"],
                    versions["action_contract_version"],
                )
            )
            reports[(condition, seed)] = payload
            for row in payload["rows"]:
                all_rows.append(
                    {
                        "condition": condition,
                        "training_seed": seed,
                        **row,
                    }
                )
            for checkpoint_steps in manifest["training"][
                "diagnostic_checkpoint_steps"
            ]:
                diagnostic_path = (
                    stage_directory
                    / condition
                    / f"seed_{seed}"
                    / (
                        "stage5_checkpoint_"
                        f"{checkpoint_steps}_evaluation.json"
                    )
                )
                diagnostic_evaluations_found += int(diagnostic_path.exists())
                if not diagnostic_path.exists():
                    raise FileNotFoundError(
                        f"missing diagnostic evaluation: {diagnostic_path}"
                    )
                diagnostic = json.loads(
                    diagnostic_path.read_text(encoding="utf-8")
                )
                if (
                    set(int(item) for item in diagnostic["seeds"])
                    != expected_eval_seeds
                ):
                    raise ValueError(
                        "diagnostic evaluation seed mismatch for "
                        f"{condition}, seed {seed}"
                    )
                for row in diagnostic["rows"]:
                    diagnostic_rows.append(
                        {
                            "condition": condition,
                            "training_seed": seed,
                            "checkpoint_steps": int(checkpoint_steps),
                            **row,
                        }
                    )

    if metadata_versions != {
        (
            manifest["contract_versions"]["observation"],
            manifest["contract_versions"]["action"],
        )
    }:
        raise ValueError("model contract versions do not match the registration")

    grouped: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(
        list
    )
    for row in all_rows:
        grouped[
            (
                str(row["condition"]),
                int(row["training_seed"]),
                str(row["scenario"]),
                str(row["controller"]),
            )
        ].append(row)

    seed_level: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        condition, training_seed, scenario, controller = key
        seeds = {int(row["seed"]) for row in rows}
        if seeds != expected_eval_seeds:
            raise ValueError(f"unmatched evaluation episodes for {key}")
        seed_level.append(
            {
                "condition": condition,
                "training_seed": training_seed,
                "scenario": scenario,
                "controller": controller,
                **_mean_rows(rows),
            }
        )

    diagnostic_grouped: dict[
        tuple[str, int, int, str, str], list[dict[str, Any]]
    ] = defaultdict(list)
    for row in diagnostic_rows:
        diagnostic_grouped[
            (
                str(row["condition"]),
                int(row["training_seed"]),
                int(row["checkpoint_steps"]),
                str(row["scenario"]),
                str(row["controller"]),
            )
        ].append(row)
    diagnostic_seed_level: list[dict[str, Any]] = []
    for key, rows in sorted(diagnostic_grouped.items()):
        condition, training_seed, checkpoint_steps, scenario, controller = key
        seeds = {int(row["seed"]) for row in rows}
        if seeds != expected_eval_seeds:
            raise ValueError(f"unmatched diagnostic episodes for {key}")
        diagnostic_seed_level.append(
            {
                "condition": condition,
                "training_seed": training_seed,
                "checkpoint_steps": checkpoint_steps,
                "scenario": scenario,
                "controller": controller,
                **_mean_rows(rows),
            }
        )

    def by_training_seed(
        condition: str,
        scenario: str,
        controller: str = "sac",
    ) -> dict[int, dict[str, float]]:
        return {
            int(row["training_seed"]): {
                metric: float(row[metric]) for metric in SCALAR_METRICS
            }
            for row in seed_level
            if row["condition"] == condition
            and row["scenario"] == scenario
            and row["controller"] == controller
        }

    def across_scenarios_from(
        source_rows: list[dict[str, Any]],
        condition: str,
        *,
        checkpoint_steps: int | None = None,
    ) -> dict[int, dict[str, float]]:
        result: dict[int, dict[str, float]] = {}
        for seed in training_seeds:
            subset = [
                row
                for row in source_rows
                if row["condition"] == condition
                and int(row["training_seed"]) == seed
                and row["controller"] == "sac"
                and (
                    checkpoint_steps is None
                    or int(row["checkpoint_steps"]) == checkpoint_steps
                )
            ]
            result[seed] = _mean_rows(subset)
        return result

    def across_scenarios(condition: str) -> dict[int, dict[str, float]]:
        return across_scenarios_from(seed_level, condition)

    def across_scenarios_controller(
        condition: str,
        controller: str,
    ) -> dict[int, dict[str, float]]:
        result: dict[int, dict[str, float]] = {}
        for seed in training_seeds:
            subset = [
                row
                for row in seed_level
                if row["condition"] == condition
                and int(row["training_seed"]) == seed
                and row["controller"] == controller
            ]
            result[seed] = _mean_rows(subset)
        return result

    contrasts: list[dict[str, Any]] = []
    for contrast_index, registered in enumerate(manifest["registered_contrasts"]):
        per_scenario = []
        scenario_names = sorted(
            {
                str(row["scenario"])
                for row in seed_level
                if row["controller"] == "sac"
            }
        )
        for scenario_index, scenario in enumerate(scenario_names):
            per_scenario.append(
                {
                    "scenario": scenario,
                    "comparison": _paired_metrics(
                        by_training_seed(registered["reference"], scenario),
                        by_training_seed(registered["candidate"], scenario),
                        resamples=args.bootstrap_resamples,
                        bootstrap_seed=20260730
                        + 1000 * contrast_index
                        + 20 * scenario_index,
                    ),
                }
            )
        contrasts.append(
            {
                **registered,
                "all_scenarios": _paired_metrics(
                    across_scenarios(registered["reference"]),
                    across_scenarios(registered["candidate"]),
                    resamples=args.bootstrap_resamples,
                    bootstrap_seed=20261730 + 1000 * contrast_index,
                ),
                "per_scenario": per_scenario,
            }
        )

    scenario_names = sorted(
        {
            str(row["scenario"])
            for row in seed_level
            if row["scenario"] != "reference"
        }
    )
    factor_responses: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(conditions):
        reference = by_training_seed(condition, "reference")
        for scenario_index, scenario in enumerate(scenario_names):
            factor_responses.append(
                {
                    "condition": condition,
                    "scenario": scenario,
                    "comparison": _paired_metrics(
                        reference,
                        by_training_seed(condition, scenario),
                        resamples=args.bootstrap_resamples,
                        bootstrap_seed=20270730
                        + 1000 * condition_index
                        + 20 * scenario_index,
                    ),
                }
            )

    controller_comparisons: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(conditions):
        candidate = across_scenarios_controller(condition, "sac")
        for baseline_index, baseline in enumerate(("fixed", "rule_aan")):
            controller_comparisons.append(
                {
                    "condition": condition,
                    "reference_controller": baseline,
                    "candidate_controller": "sac",
                    "comparison": _paired_metrics(
                        across_scenarios_controller(condition, baseline),
                        candidate,
                        resamples=args.bootstrap_resamples,
                        bootstrap_seed=20290730
                        + 1000 * condition_index
                        + 100 * baseline_index,
                    ),
                }
            )

    condition_summaries: list[dict[str, Any]] = []
    for condition in conditions:
        condition_seed_metrics = across_scenarios(condition)
        condition_rows = [
            row
            for row in all_rows
            if row["condition"] == condition and row["controller"] == "sac"
        ]
        boundary_names = sorted(
            {
                name
                for row in condition_rows
                for name in row["action_upper_boundary_fraction"]
            }
            | {
                name
                for row in condition_rows
                for name in row["action_lower_boundary_fraction"]
            }
        )
        condition_summaries.append(
            {
                "condition": condition,
                "sac_metrics": {
                    metric: float(
                        np.mean(
                            [
                                condition_seed_metrics[seed][metric]
                                for seed in training_seeds
                            ]
                        )
                    )
                    for metric in SCALAR_METRICS
                },
                "mean_upper_boundary_fraction": {
                    name: float(
                        np.mean(
                            [
                                float(
                                    row["action_upper_boundary_fraction"].get(
                                        name, 0.0
                                    )
                                )
                                for row in condition_rows
                            ]
                        )
                    )
                    for name in boundary_names
                },
                "mean_lower_boundary_fraction": {
                    name: float(
                        np.mean(
                            [
                                float(
                                    row["action_lower_boundary_fraction"].get(
                                        name, 0.0
                                    )
                                )
                                for row in condition_rows
                            ]
                        )
                    )
                    for name in boundary_names
                },
            }
        )

    training_course_diagnostics: list[dict[str, Any]] = []
    diagnostic_steps = [
        int(value)
        for value in manifest["training"]["diagnostic_checkpoint_steps"]
    ]
    if len(diagnostic_steps) != 1:
        raise ValueError("Stage 5 aggregation expects one diagnostic checkpoint")
    diagnostic_steps_value = diagnostic_steps[0]
    for condition_index, condition in enumerate(conditions):
        training_course_diagnostics.append(
            {
                "condition": condition,
                "reference_endpoint": f"{diagnostic_steps_value}_steps",
                "candidate_endpoint": (
                    f"{manifest['training']['primary_endpoint_steps']}_steps"
                ),
                "comparison": _paired_metrics(
                    across_scenarios_from(
                        diagnostic_seed_level,
                        condition,
                        checkpoint_steps=diagnostic_steps_value,
                    ),
                    across_scenarios(condition),
                    resamples=args.bootstrap_resamples,
                    bootstrap_seed=20280730 + 1000 * condition_index,
                ),
            }
        )

    validity_rows = all_rows + diagnostic_rows
    numerical_failures = sum(
        bool(row["numerical_failure"]) for row in validity_rows
    )
    force_limited = sum(
        float(row["force_limit_fraction"]) > 0.0 for row in validity_rows
    )
    safety_events = sum(
        int(row["safety_event_count"]) for row in validity_rows
    )
    result: dict[str, Any] = {
        "registration": str(args.manifest),
        "scope": "registered_stage5_finite_budget_simulation",
        "completion": {
            "models_found": models_found,
            "evaluations_found": evaluations_found,
            "diagnostic_evaluations_found": (
                diagnostic_evaluations_found
            ),
            "expected_each": 20,
        },
        "statistical_unit": (
            "trained policy seed after averaging five matched evaluation "
            "episodes within each scenario and weighting scenarios equally"
        ),
        "validity": {
            "contract_versions": sorted(
                [list(version) for version in metadata_versions]
            ),
            "numerical_failure_episode_count": numerical_failures,
            "force_limited_episode_count": force_limited,
            "safety_event_count": safety_events,
            "all_evaluation_seed_sets_matched": True,
        },
        "registered_contrasts": contrasts,
        "controller_comparisons": controller_comparisons,
        "condition_summaries": condition_summaries,
        "factor_responses": factor_responses,
        "training_course_diagnostics": training_course_diagnostics,
        "trained_policy_seed_level": seed_level,
        "diagnostic_trained_policy_seed_level": diagnostic_seed_level,
    }
    json_path = stage_directory / args.output_json
    markdown_path = stage_directory / args.output_markdown
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_markdown(result, markdown_path)
    print(json_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
