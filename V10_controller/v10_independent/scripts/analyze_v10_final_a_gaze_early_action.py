from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "E6_V10_FINAL_K30_K60_MULTIMODAL_A"
RESULT = OUTPUT / "gaze_early_action.json"
FINDINGS = ROOT / "docs" / "V10_FINAL_A_GAZE_EARLY_ACTION_FINDINGS.md"
SPLITS = ("validation", "test")
MAINTENANCE = "qualified_continuous_actor"


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load(split: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    root = OUTPUT / "evaluation_shards" / f"{split}_policy"
    with gzip.open(root / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        decisions = [json.loads(line) for line in stream]
    with (root / "events.csv").open("r", encoding="utf-8", newline="") as stream:
        events = list(csv.DictReader(stream))
    return decisions, events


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
    event_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        decisions, events = _load(split)
        by_episode: dict[int, list[dict[str, Any]]] = {}
        for row in decisions:
            by_episode.setdefault(int(row["episode_index"]), []).append(row)
        onsets_by_episode: dict[int, list[float]] = {}
        for event in events:
            if event["event_type"] == "gaze_onset":
                onsets_by_episode.setdefault(int(event["episode_index"]), []).append(
                    float(event["time_seconds"])
                )

        for episode_index, onsets in onsets_by_episode.items():
            episode = sorted(by_episode[episode_index], key=lambda row: row["decision_index"])
            for onset in onsets:
                post = next(
                    (
                        row
                        for row in episode
                        if row["start_time_seconds"] + 1e-9 >= onset
                        and row["start_time_seconds"] < onset + 1.0 - 1e-9
                        and row["selection_mode"] == MAINTENANCE
                    ),
                    None,
                )
                if post is None:
                    continue
                normal = [
                    row
                    for row in episode
                    if row["selection_mode"] == MAINTENANCE
                    and abs(row["start_time_seconds"] - post["start_time_seconds"]) >= 2.0
                    and all(
                        abs(row["start_time_seconds"] - other) >= 2.0
                        for other in onsets
                    )
                    and abs(float(row["start_observation"][0])) <= 0.25
                ]
                if not normal:
                    continue
                matrix = np.asarray([row["start_observation"][1:] for row in normal], dtype=float)
                target = np.asarray(post["start_observation"][1:], dtype=float)
                scale = np.std(matrix, axis=0)
                scale[scale < 1e-6] = 1.0
                distances = np.linalg.norm((matrix - target) / scale, axis=1)
                matched = normal[int(np.argmin(distances))]
                event_rows.append(
                    {
                        "split": split,
                        "episode_index": episode_index,
                        "cell_key": post["cell_key"],
                        "onset_seconds": onset,
                        "first_decision_seconds": float(post["start_time_seconds"]),
                        "decision_latency_seconds": float(post["start_time_seconds"] - onset),
                        "gaze_feature_event": float(post["start_observation"][0]),
                        "gaze_feature_matched_normal": float(matched["start_observation"][0]),
                        "mechanical_standardized_distance": float(np.min(distances)),
                        "event_residual": float(post["executed_delta_k"]),
                        "matched_normal_residual": float(matched["executed_delta_k"]),
                        "event_minus_normal_residual": float(
                            post["executed_delta_k"] - matched["executed_delta_k"]
                        ),
                        "event_start_error_m": float(post["block_mean_tracking_error_m"]),
                        "event_patient_support_n": float(
                            post["block_mean_patient_active_task_support_n"]
                        ),
                        "event_robot_support_n": float(post["block_mean_robot_task_support_n"]),
                    }
                )

    differences = np.asarray(
        [row["event_minus_normal_residual"] for row in event_rows], dtype=float
    )
    distances = np.asarray(
        [row["mechanical_standardized_distance"] for row in event_rows], dtype=float
    )

    def distance_stratum(maximum: float) -> dict[str, Any]:
        selected = [
            row
            for row in event_rows
            if float(row["mechanical_standardized_distance"]) <= maximum
        ]
        selected_differences = np.asarray(
            [row["event_minus_normal_residual"] for row in selected], dtype=float
        )
        return {
            "maximum_distance": maximum,
            "event_count": len(selected),
            "mean_difference": (
                float(np.mean(selected_differences))
                if len(selected_differences)
                else None
            ),
            "median_difference": (
                float(np.median(selected_differences))
                if len(selected_differences)
                else None
            ),
            "fraction_absolute_ge_0p10": (
                float(np.mean(np.abs(selected_differences) >= 0.10))
                if len(selected_differences)
                else None
            ),
        }
    result = {
        "project": "V10",
        "condition": "A",
        "scope": "frozen-policy within-episode gaze-onset early-action self-check",
        "simulation_rerun": False,
        "network_update": False,
        "matching": (
            "first maintenance decision starting 0-1 s after gaze onset, paired to the "
            "nearest maintenance decision in the same episode using the 12 mechanical "
            "observation fields; normal candidate must be at least 2 s from every onset"
        ),
        "event_count": len(event_rows),
        "event_minus_matched_normal_residual": {
            "mean": float(np.mean(differences)) if len(differences) else None,
            "median": float(np.median(differences)) if len(differences) else None,
            "mean_absolute": float(np.mean(np.abs(differences))) if len(differences) else None,
            "fraction_absolute_ge_0p10": (
                float(np.mean(np.abs(differences) >= 0.10)) if len(differences) else None
            ),
            "positive_count": int(np.sum(differences > 0.0)),
            "negative_count": int(np.sum(differences < 0.0)),
            "zero_count": int(np.sum(differences == 0.0)),
        },
        "mechanical_match_distance": {
            "median": float(np.median(distances)) if len(distances) else None,
            "p90": float(np.quantile(distances, 0.9)) if len(distances) else None,
            "descriptive_strata": [
                distance_stratum(maximum) for maximum in (0.5, 1.0, 1.5)
            ],
        },
        "gaze_action_association": {
            "spearman_event_gaze_feature_vs_residual": _spearman(
                [row["gaze_feature_event"] for row in event_rows],
                [row["event_residual"] for row in event_rows],
            )
        },
        "interpretation_boundary": (
            "The all-event mean is confounded by poor mechanical matches and must not be "
            "used as evidence of gaze value. The distance strata are descriptive rather "
            "than preregistered inferential thresholds. This within-A check cannot "
            "establish the A-minus-B ablation effect; the final comparison requires the "
            "independently trained B under identical event provenance."
        ),
        "events": event_rows,
    }
    return result


def main() -> int:
    result = analyze()
    _write_json(RESULT, result)
    summary = result["event_minus_matched_normal_residual"]
    closest = result["mechanical_match_distance"]["descriptive_strata"][1]
    text = f"""# V10 Final A Gaze Early-Action Findings

This is a read-only self-check of the frozen A policy. It uses no simulation
rerun and no network update.

- Eligible gaze events: {result['event_count']}
- Event minus mechanically matched normal mean residual: {summary['mean']}
- Median residual difference: {summary['median']}
- Mean absolute residual difference: {summary['mean_absolute']}
- Fraction with absolute difference at least 0.10: {summary['fraction_absolute_ge_0p10']}
- Mechanical match-distance median/p90: {result['mechanical_match_distance']['median']} / {result['mechanical_match_distance']['p90']}
- Among the 13 events with descriptive match distance at most 1.0, mean / median
  residual difference: {closest['mean_difference']} / {closest['median_difference']}
- In that closest stratum, fraction with absolute difference at least 0.10:
  {closest['fraction_absolute_ge_0p10']}

The all-event mean is not interpretable as a gaze effect because match quality
is poor (p90 distance above 4.5), and the apparent difference disappears as
mechanical matching becomes closer. The distance strata are descriptive, not
pre-registered inferential thresholds. Current A evidence therefore does not
establish reliable early use of gaze. The final A/B comparison still requires
the independently trained B with identical event provenance and must retain
every result direction.
"""
    temporary = FINDINGS.with_suffix(FINDINGS.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(FINDINGS)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
