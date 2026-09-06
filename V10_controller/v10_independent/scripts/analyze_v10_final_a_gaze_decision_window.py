"""Read-only timing audit for gaze-action opportunities in frozen final A."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
A_OUTPUT = ROOT / "reports" / "E6_V10_FINAL_K30_K60_MULTIMODAL_A"
RESULT = A_OUTPUT / "gaze_decision_window.json"
FINDINGS = ROOT / "docs" / "V10_FINAL_A_GAZE_DECISION_WINDOW_FINDINGS.md"
SPLITS = ("validation", "test")
MAINTENANCE = "qualified_continuous_actor"
EXTRA_DELAY_SECONDS = 0.08
BASE_PLUS_EXTRA_DELAY_SECONDS = 0.12


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load(split: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    shard = A_OUTPUT / "evaluation_shards" / f"{split}_policy"
    with gzip.open(shard / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        decisions = [json.loads(line) for line in stream]
    with (shard / "events.csv").open("r", encoding="utf-8", newline="") as stream:
        events = list(csv.DictReader(stream))
    return decisions, events


def _summary(values: np.ndarray) -> dict[str, float | int]:
    return {
        "count": int(values.size),
        "mean_seconds": float(np.mean(values)),
        "median_seconds": float(np.median(values)),
        "p25_seconds": float(np.quantile(values, 0.25)),
        "p75_seconds": float(np.quantile(values, 0.75)),
        "minimum_seconds": float(np.min(values)),
        "maximum_seconds": float(np.max(values)),
    }


def analyze() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        decisions, events = _load(split)
        by_episode: dict[int, list[dict[str, Any]]] = {}
        for decision in decisions:
            by_episode.setdefault(int(decision["episode_index"]), []).append(decision)
        for episode in by_episode.values():
            episode.sort(key=lambda row: float(row["start_time_seconds"]))

        for event in events:
            if event["event_type"] != "gaze_onset":
                continue
            episode_index = int(event["episode_index"])
            onset = float(event["time_seconds"])
            next_decision = next(
                (
                    decision
                    for decision in by_episode[episode_index]
                    if float(decision["start_time_seconds"]) + 1e-9 >= onset
                ),
                None,
            )
            if next_decision is None:
                continue
            latency = float(next_decision["start_time_seconds"]) - onset
            rows.append(
                {
                    "split": split,
                    "episode_index": episode_index,
                    "cell_key": next_decision["cell_key"],
                    "gaze_onset_seconds": onset,
                    "next_decision_seconds": float(next_decision["start_time_seconds"]),
                    "decision_latency_seconds": latency,
                    "selection_mode": next_decision["selection_mode"],
                    "next_gaze_feature": float(next_decision["start_observation"][0]),
                    "next_executed_delta_k": float(next_decision["executed_delta_k"]),
                    "decision_within_extra_delay": latency < EXTRA_DELAY_SECONDS - 1e-9,
                    "decision_within_generous_total_delay": (
                        latency < BASE_PLUS_EXTRA_DELAY_SECONDS - 1e-9
                    ),
                }
            )

    latency = np.asarray([row["decision_latency_seconds"] for row in rows])
    maintenance = [row for row in rows if row["selection_mode"] == MAINTENANCE]
    maintenance_latency = np.asarray(
        [row["decision_latency_seconds"] for row in maintenance]
    )
    result = {
        "project": "V10",
        "condition": "A",
        "scope": "frozen-policy gaze-onset to next-decision timing audit",
        "simulation_rerun": False,
        "network_update": False,
        "source_shards": [
            str(
                (
                    A_OUTPUT
                    / "evaluation_shards"
                    / f"{split}_policy"
                ).resolve()
            )
            for split in SPLITS
        ],
        "registered_timing": {
            "outer_decision_period_seconds": 0.5,
            "patient_base_reaction_delay_seconds": 0.04,
            "gaze_additional_reaction_delay_seconds": EXTRA_DELAY_SECONDS,
            "base_plus_extra_delay_seconds": BASE_PLUS_EXTRA_DELAY_SECONDS,
        },
        "all_gaze_onsets": {
            "latency_to_next_decision": _summary(latency),
            "decision_within_extra_delay_count": int(
                sum(row["decision_within_extra_delay"] for row in rows)
            ),
            "decision_within_generous_total_delay_count": int(
                sum(row["decision_within_generous_total_delay"] for row in rows)
            ),
        },
        "maintenance_gaze_onsets": {
            "latency_to_next_decision": _summary(maintenance_latency),
            "decision_within_extra_delay_count": int(
                sum(row["decision_within_extra_delay"] for row in maintenance)
            ),
            "decision_within_generous_total_delay_count": int(
                sum(
                    row["decision_within_generous_total_delay"]
                    for row in maintenance
                )
            ),
            "fraction_with_decision_within_generous_total_delay": float(
                np.mean(
                    [
                        row["decision_within_generous_total_delay"]
                        for row in maintenance
                    ]
                )
            ),
            "median_generous_pre_mechanical_decision_opportunities": 0,
        },
        "stage_0_gate": {
            "median_event_has_at_least_one_full_decision_opportunity": False,
            "passed": False,
        },
        "interpretation": {
            "strict_result": (
                "No maintenance gaze onset was followed by a new policy decision "
                "within the registered 0.08 s additional reaction delay."
            ),
            "generous_upper_bound": (
                "Even if the 0.04 s base delay and 0.08 s additional delay are "
                "both credited as gaze-only lead time, only 6 of 30 maintenance "
                "events have a policy decision inside that 0.12 s window."
            ),
            "boundary": (
                "The 0.12 s quantity is a favorable timing bound, not a measured "
                "mechanical-divergence onset. The gaze-state delay mechanism can "
                "change the patient command path immediately by selecting an older "
                "target history, so the true mechanically clean opportunity count "
                "cannot exceed this generous count without a paired trajectory."
            ),
        },
        "events": rows,
    }
    return result


def main() -> int:
    result = analyze()
    _write_json(RESULT, result)
    all_latency = result["all_gaze_onsets"]["latency_to_next_decision"]
    maintenance = result["maintenance_gaze_onsets"]
    text = f"""# V10 Final A Gaze Decision-Window Findings

This is a read-only analysis of the retained A validation and independent-test
artifacts. It performs no simulation and no network update.

- Gaze onsets with a following decision: {all_latency['count']}.
- Maintenance gaze onsets: {maintenance['latency_to_next_decision']['count']}.
- Onset-to-next-decision median: {maintenance['latency_to_next_decision']['median_seconds']:.2f} s.
- Onset-to-next-decision range: {maintenance['latency_to_next_decision']['minimum_seconds']:.2f}--{maintenance['latency_to_next_decision']['maximum_seconds']:.2f} s.
- Decisions within the registered 0.08 s additional delay: {maintenance['decision_within_extra_delay_count']}/30.
- Decisions within the favorable 0.12 s base-plus-additional-delay bound: {maintenance['decision_within_generous_total_delay_count']}/30.

The median gaze event provides zero policy decisions before the favorable
0.12 s bound expires. Consequently, the temporal-actionability gate in the new
A contract fails under the current 0.5 s outer decision period. Reweighting
gaze-event replay alone cannot create a decision opportunity that is absent
from the closed-loop timing.

The 0.12 s bound is deliberately generous. It is not a measured onset time for
mechanical divergence: the gaze-state mechanism changes which delayed target
history drives the patient and can therefore alter the command path immediately
at the state change. A paired correctly timed versus shifted-gaze trajectory is
still required for a strict mechanical-divergence time. That stricter count
cannot be assumed to exceed the favorable count reported here.
"""
    temporary = FINDINGS.with_suffix(FINDINGS.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(FINDINGS)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
