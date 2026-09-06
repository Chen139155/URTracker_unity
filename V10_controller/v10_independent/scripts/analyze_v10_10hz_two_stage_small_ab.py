"""Read-only failure and personalization analysis for the corrected small A/B."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports" / "E9_V10_10HZ_TWO_STAGE_SMALL_AB_20260813"


def _load(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _therapy_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    therapy = [row for row in rows if row["mode"] == "therapy"]
    actions = np.asarray([row["requested_delta_k"] for row in therapy], dtype=float)
    return {
        "therapy_decisions": len(therapy),
        "median_delta_k": float(np.median(actions)),
        "minimum_delta_k": float(np.min(actions)),
        "maximum_delta_k": float(np.max(actions)),
        "fraction_at_upper_bound": float(np.mean(np.isclose(actions, 1.2))),
        "reduction_hold_decisions": sum(
            row["reduction_hold_status"] in {"started_reduction", "holding_reduction"}
            for row in therapy
        ),
    }


def main() -> int:
    report_path = RUN / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    evaluation = RUN / "paired_evaluation"
    rows = []
    exact_pairs = []
    for source in (49, 60):
        traces: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for controller in ("A", "A_shifted", "B"):
            for branch in ("challenge_responsive", "persistent_low"):
                path = evaluation / f"source_{source}_{controller}_{branch}" / "decision.jsonl.gz"
                trace = _load(path)
                traces[(controller, branch)] = trace
                rows.append(
                    {
                        "source": source,
                        "controller": controller,
                        "branch": branch,
                        **_therapy_summary(trace),
                    }
                )
        for controller in ("A", "A_shifted", "B"):
            responsive = traces[(controller, "challenge_responsive")]
            persistent = traces[(controller, "persistent_low")]
            exact_pairs.append(
                {
                    "source": source,
                    "controller": controller,
                    "responsive_and_persistent_requested_actions_equal": np.array_equal(
                        [row["requested_delta_k"] for row in responsive],
                        [row["requested_delta_k"] for row in persistent],
                    ),
                    "responsive_and_persistent_modes_equal": [row["mode"] for row in responsive]
                    == [row["mode"] for row in persistent],
                }
            )
        exact_pairs.append(
            {
                "source": source,
                "controller": "A_timing_attribution",
                "correct_and_shifted_requested_actions_equal": np.array_equal(
                    [row["requested_delta_k"] for row in traces[("A", "challenge_responsive")]],
                    [row["requested_delta_k"] for row in traces[("A_shifted", "challenge_responsive")]],
                ),
            }
        )

    result = {
        "project": "V10",
        "configuration_revision": "V10-R20260807-04",
        "observation_contract": "1.0-immediate-task-frame-observable",
        "action_contract": "0.5-upper-range-calibrated",
        "source_report": str(report_path.resolve()),
        "source_report_sha256": _sha256(report_path),
        "scientific_gate_passed": bool(report["all_passed"]),
        "therapy_action_summaries": rows,
        "exact_pair_checks": exact_pairs,
        "personalization_assessment": {
            "ability_axis": {
                "status": "retained_prior_complete_B_evidence_not_retested_in_small_A",
                "reason": "the unchanged ability mechanism retains the complete-B low/medium/high maintenance gradient, but both small frozen sources are low-ability and cannot separately certify the new A checkpoint",
                "claim_allowed": True,
            },
            "participation_axis_A": {
                "status": "inconclusive_low_ability_saturation",
                "reason": "both frozen sources were low-ability, for which retained complete-B evidence already uses near-upper maintenance assistance; identical responsive/persistent paths do not establish participation use, but upper assistance alone cannot falsify it without action headroom",
                "claim_allowed": False,
            },
            "gaze_timing_attribution_A": {
                "status": "inconclusive_low_ability_saturation",
                "reason": "correctly timed and shifted A were identical on two low-ability events, but both events lacked demonstrated assistance headroom and therefore cannot require a gaze-dependent action difference",
                "claim_allowed": False,
            },
            "participation_axis_B": {
                "status": "not_established",
                "reason": "the frozen B policy entered lower assistance, but responsive and persistent requested-action paths were identical in both low-ability sources, so this gate did not establish a participation effect",
                "claim_allowed": False,
            },
        },
        "stop_decision": {
            "complete_A_started": False,
            "complete_B_started": False,
            "small_checkpoints_deployable": False,
            "reason": "the low-ability-only frozen gate did not establish gaze or participation use and is not valid evidence for changing the learner; register medium/high-ability headroom events before any redesign or training",
        },
    }
    output = RUN / "personalization_and_failure_analysis.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["personalization_assessment"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
