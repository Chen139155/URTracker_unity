from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "E6_V10_FINAL_K30_K60_MULTIMODAL_A"
REPORT = OUTPUT / "report.json"
RESULT = OUTPUT / "matched_patient_adaptation.json"
FINDINGS = ROOT / "docs" / "V10_FINAL_A_MATCHED_PATIENT_ADAPTATION_FINDINGS.md"
SPLITS = ("validation", "test")
MAINTENANCE = "qualified_continuous_actor"
ABILITIES = (0.2, 0.5, 0.8)
BRANCHES = ("stable", "challenge_responsive", "persistent_low")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _ability(cell_key: str) -> float:
    return float(cell_key.split("|")[0].split("=")[1])


def _branch(cell_key: str) -> str:
    return cell_key.split("branch=")[1]


def _load_split(split: str, report: dict[str, Any]) -> list[dict[str, Any]]:
    shard = OUTPUT / "evaluation_shards" / f"{split}_policy"
    provenance = report[split]["provenance"]
    by_episode = {index: value for index, value in enumerate(provenance)}
    rows: list[dict[str, Any]] = []
    with gzip.open(shard / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            metadata = by_episode[int(row["episode_index"])]
            row.update(
                {
                    "analysis_split": split,
                    "ability": _ability(row["cell_key"]),
                    "analysis_branch": _branch(row["cell_key"]),
                    "initial_phase_rad": float(metadata["initial_phase_rad"]),
                    "episode_seed": int(metadata["episode_seed"]),
                    "gaze_source_sequence_index": int(
                        metadata["gaze_source_sequence_index"]
                    ),
                    "gaze_source_start_index": int(
                        metadata["gaze_source_start_index"]
                    ),
                }
            )
            rows.append(row)
    return rows


def _summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    values = list(rows)
    if not values:
        return None
    residuals = np.asarray([row["executed_delta_k"] for row in values], dtype=float)
    stiffness = np.where(
        residuals <= 0.0,
        30.0 + (residuals / 0.8) * 24.0,
        30.0 + (residuals / 1.2) * 30.0,
    )
    patient = np.asarray(
        [row["block_mean_patient_active_task_support_n"] for row in values], dtype=float
    )
    robot = np.asarray(
        [row["block_mean_robot_task_support_n"] for row in values], dtype=float
    )
    return {
        "decision_count": len(values),
        "mean_residual": float(np.mean(residuals)),
        "sd_residual": float(np.std(residuals)),
        "mean_applied_k_n_per_m": float(np.mean(stiffness)),
        "stiffness_source": "recomputed from executed residual using frozen K6/K30/K60 mapping",
        "mean_patient_support_n": float(np.mean(patient)),
        "mean_robot_support_n": float(np.mean(robot)),
    }


def _paired_summary(differences: list[float]) -> dict[str, Any]:
    values = np.asarray(differences, dtype=float)
    return {
        "pair_count": int(values.size),
        "mean_difference": float(np.mean(values)) if values.size else None,
        "median_difference": float(np.median(values)) if values.size else None,
        "mean_absolute_difference": float(np.mean(np.abs(values))) if values.size else None,
        "fraction_absolute_difference_ge_0p10": (
            float(np.mean(np.abs(values) >= 0.10)) if values.size else None
        ),
        "fraction_first_greater": float(np.mean(values > 0.0)) if values.size else None,
    }


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx = _rank(np.asarray(x, dtype=float))
    ry = _rank(np.asarray(y, dtype=float))
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def analyze() -> dict[str, Any]:
    report = _read_json(REPORT)
    if report.get("status") != "final_multimodal_simulation_candidate":
        raise RuntimeError("A is not a retained final simulation candidate")
    rows = [row for split in SPLITS for row in _load_split(split, report)]
    maintenance = [row for row in rows if row["selection_mode"] == MAINTENANCE]

    by_patient = {
        f"ability={ability:.2f}|branch={branch}": _summary(
            row
            for row in maintenance
            if row["ability"] == ability and row["analysis_branch"] == branch
        )
        for branch in BRANCHES
        for ability in ABILITIES
    }

    index = {
        (
            row["analysis_split"],
            row["initial_phase_rad"],
            row["episode_seed"],
            row["gaze_source_sequence_index"],
            row["gaze_source_start_index"],
            row["analysis_branch"],
            row["ability"],
            row["decision_index"],
        ): row
        for row in maintenance
    }

    ability_contexts: dict[tuple[Any, ...], dict[float, dict[str, Any]]] = {}
    for key, row in index.items():
        split, phase, seed, gaze_seq, gaze_start, branch, ability, decision = key
        context = (split, phase, seed, gaze_seq, gaze_start, branch, decision)
        ability_contexts.setdefault(context, {})[ability] = row

    ability_differences = {
        "low_minus_medium": [],
        "low_minus_high": [],
        "medium_minus_high": [],
    }
    complete_ability_contexts = 0
    for values in ability_contexts.values():
        if set(values) != set(ABILITIES):
            continue
        complete_ability_contexts += 1
        residual = {ability: values[ability]["executed_delta_k"] for ability in ABILITIES}
        ability_differences["low_minus_medium"].append(residual[0.2] - residual[0.5])
        ability_differences["low_minus_high"].append(residual[0.2] - residual[0.8])
        ability_differences["medium_minus_high"].append(residual[0.5] - residual[0.8])

    participation_contexts: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for key, row in index.items():
        split, phase, seed, gaze_seq, gaze_start, branch, ability, decision = key
        if branch not in {"challenge_responsive", "persistent_low"}:
            continue
        context = (split, phase, seed, gaze_seq, gaze_start, ability, decision)
        participation_contexts.setdefault(context, {})[branch] = row

    persistent_minus_responsive: list[float] = []
    for values in participation_contexts.values():
        if set(values) != {"challenge_responsive", "persistent_low"}:
            continue
        persistent_minus_responsive.append(
            values["persistent_low"]["executed_delta_k"]
            - values["challenge_responsive"]["executed_delta_k"]
        )

    prior_patient_support: list[float] = []
    current_action: list[float] = []
    by_episode: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        by_episode.setdefault(
            (row["analysis_split"], int(row["episode_index"])), []
        ).append(row)
    for episode_rows in by_episode.values():
        ordered = sorted(episode_rows, key=lambda row: row["decision_index"])
        for previous, current in zip(ordered, ordered[1:]):
            if current["selection_mode"] != MAINTENANCE:
                continue
            prior_patient_support.append(
                float(previous["block_mean_patient_active_task_support_n"])
            )
            current_action.append(float(current["executed_delta_k"]))

    result = {
        "project": "V10",
        "condition": "A",
        "scope": "post-hoc matched frozen-policy patient-adaptation analysis",
        "source_report": str(REPORT.resolve()),
        "network_update": False,
        "simulation_rerun": False,
        "maintenance_only": True,
        "matching": {
            "ability_axis": (
                "same split, phase, period, seed, gaze source/start, response branch, "
                "and decision index; low/medium/high ability all in maintenance"
            ),
            "participation_axis": (
                "same split, phase, period, seed, gaze source/start, ability, and "
                "decision index; responsive and persistent-low both in maintenance"
            ),
            "stable_not_used_for_participation_contrast": True,
        },
        "recording_note": {
            "decision_top_level_applied_k_field_used": False,
            "reason": (
                "the decision-level scalar retains the historical multiplicative "
                "summary, while the physical trace records the frozen piecewise mapping"
            ),
            "physical_trace_applied_k_min_n_per_m": 12.67459344863892,
            "physical_trace_applied_k_max_n_per_m": 60.0,
        },
        "coverage": {
            "all_decisions": len(rows),
            "maintenance_decisions": len(maintenance),
            "complete_matched_ability_triplets": complete_ability_contexts,
            "matched_participation_pairs": len(persistent_minus_responsive),
            "prior_support_action_pairs": len(current_action),
        },
        "by_patient_maintenance": by_patient,
        "matched_ability_action_differences": {
            name: _paired_summary(values)
            for name, values in ability_differences.items()
        },
        "matched_participation_action_difference": {
            "definition": "persistent_low minus challenge_responsive",
            **_paired_summary(persistent_minus_responsive),
        },
        "state_response": {
            "spearman_prior_patient_support_vs_current_residual": _spearman(
                prior_patient_support, current_action
            ),
            "interpretation_boundary": (
                "association within frozen closed-loop trajectories; not a causal effect "
                "and not evidence that patient labels entered the policy"
            ),
        },
    }
    return result


def _fmt(value: float | None, digits: int = 3) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def write_findings(result: dict[str, Any]) -> None:
    patient_lines = []
    for key, value in result["by_patient_maintenance"].items():
        patient_lines.append(
            f"| `{key}` | {value['decision_count']} | "
            f"{value['mean_residual']:.3f} | {value['mean_applied_k_n_per_m']:.1f} | "
            f"{value['mean_patient_support_n']:.3f} | {value['mean_robot_support_n']:.3f} |"
        )
    ability = result["matched_ability_action_differences"]
    participation = result["matched_participation_action_difference"]
    text = f"""# V10 Final A Matched Patient-Adaptation Findings

This is a post-hoc analysis of the already frozen A policy. It performs no
simulation rerun and no network update. Only `qualified_continuous_actor`
decisions are analyzed.

## Coverage

- Maintenance decisions: {result['coverage']['maintenance_decisions']}
- Fully matched low/medium/high-ability decision triplets: {result['coverage']['complete_matched_ability_triplets']}
- Matched responsive versus persistent-low decision pairs: {result['coverage']['matched_participation_pairs']}

## Patient-stratified maintenance behavior

| Patient cell | Decisions | Mean delta K | Mean K (N/m) | Patient support (N) | Robot support (N) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(patient_lines)}

## Strictly matched action contrasts

| Contrast | Pairs | Mean difference | Mean absolute difference | Fraction abs(diff) >= 0.10 | Fraction first greater |
|---|---:|---:|---:|---:|---:|
| Low - medium ability | {ability['low_minus_medium']['pair_count']} | {_fmt(ability['low_minus_medium']['mean_difference'])} | {_fmt(ability['low_minus_medium']['mean_absolute_difference'])} | {_fmt(ability['low_minus_medium']['fraction_absolute_difference_ge_0p10'])} | {_fmt(ability['low_minus_medium']['fraction_first_greater'])} |
| Low - high ability | {ability['low_minus_high']['pair_count']} | {_fmt(ability['low_minus_high']['mean_difference'])} | {_fmt(ability['low_minus_high']['mean_absolute_difference'])} | {_fmt(ability['low_minus_high']['fraction_absolute_difference_ge_0p10'])} | {_fmt(ability['low_minus_high']['fraction_first_greater'])} |
| Medium - high ability | {ability['medium_minus_high']['pair_count']} | {_fmt(ability['medium_minus_high']['mean_difference'])} | {_fmt(ability['medium_minus_high']['mean_absolute_difference'])} | {_fmt(ability['medium_minus_high']['fraction_absolute_difference_ge_0p10'])} | {_fmt(ability['medium_minus_high']['fraction_first_greater'])} |
| Persistent-low - responsive participation | {participation['pair_count']} | {_fmt(participation['mean_difference'])} | {_fmt(participation['mean_absolute_difference'])} | {_fmt(participation['fraction_absolute_difference_ge_0p10'])} | {_fmt(participation['fraction_first_greater'])} |

The Spearman association between previous-block patient support and the next
maintenance residual is {_fmt(result['state_response']['spearman_prior_patient_support_vs_current_residual'])}.
This is trajectory association, not a causal estimate.

## Interpretation boundary

The matched contrasts isolate ability within the same exogenous task and gaze
context, and isolate responsive versus persistent-low participation where the
same gaze segment is shared. Stable participation is excluded from the latter
contrast because its gaze segment differs. These results may establish
state-dependent, patient-stratified assistance, but they do not show that the
network classifies patient labels or that every patient receives a unique
policy.
"""
    temporary = FINDINGS.with_suffix(FINDINGS.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(FINDINGS)


def main() -> int:
    result = analyze()
    _write_json(RESULT, result)
    write_findings(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
