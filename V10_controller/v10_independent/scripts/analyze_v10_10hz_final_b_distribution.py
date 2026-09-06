"""Correct the boundary-mass interpretation of the completed 10 Hz B run."""

from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "V10_10HZ_FINAL_B_20260814" / "report.json"
OUTPUT = SOURCE.parent / "distribution_correction.json"
GRID_STEP = 0.025


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decisions(shard: str) -> list[dict]:
    with gzip.open(Path(shard) / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def run(output: Path = OUTPUT) -> dict:
    report = json.loads(SOURCE.read_text(encoding="utf-8"))
    grouped: dict[tuple[float, str], list[float]] = defaultdict(list)
    for split in ("validation", "test"):
        for episode in report[split]["metrics"]:
            therapy = [
                float(row["requested_delta_k"])
                for row in _decisions(episode["shard"])
                if row["mode"] == "therapy"
            ]
            grouped[(float(episode["ability"]), str(episode["branch"]))].extend(therapy)
    cells = {}
    for (ability, branch), actions in sorted(grouped.items()):
        values = np.asarray(actions, dtype=np.float64)
        cells[f"ability={ability:.1f}|branch={branch}"] = {
            "decision_count": int(values.size),
            "mean_delta_k": float(np.mean(values)),
            "median_delta_k": float(np.median(values)),
            "maximum_assistance_fraction": float(
                np.mean(np.isclose(values, 1.2, atol=1e-12, rtol=0.0))
            ),
            "quantiles": {
                str(q): float(np.quantile(values, q))
                for q in (0.10, 0.25, 0.50, 0.75, 0.90)
            },
        }

    by_ability = {}
    for ability in (0.2, 0.5, 0.8):
        by_ability[str(ability)] = float(
            np.mean(
                [
                    cells[f"ability={ability:.1f}|branch={branch}"][
                        "maximum_assistance_fraction"
                    ]
                    for branch in ("stable", "challenge_responsive", "persistent_low")
                ]
            )
        )
    persistent_exceeds_stable = {
        str(ability): (
            cells[f"ability={ability:.1f}|branch=persistent_low"][
                "maximum_assistance_fraction"
            ]
            > cells[f"ability={ability:.1f}|branch=stable"][
                "maximum_assistance_fraction"
            ]
        )
        for ability in (0.2, 0.5, 0.8)
    }

    recurrences = []
    for episode in report["long"]["metrics"]:
        rows = _decisions(episode["shard"])
        for index in range(1, len(rows)):
            if rows[index]["mode"] != "recovery" or rows[index - 1]["mode"] != "therapy":
                continue
            before = float(
                np.median(
                    [
                        row["requested_delta_k"]
                        for row in rows[max(0, index - 5) : index]
                    ]
                )
            )
            after = float(
                max(
                    row["requested_delta_k"]
                    for row in rows[index : min(len(rows), index + 5)]
                )
            )
            recurrences.append({
                "pre_delta_k": before,
                "post_max_delta_k": after,
                "increase": after - before,
            })
    result = {
        "scope": "read-only distribution correction for complete 10 Hz B",
        "source_report": str(SOURCE.resolve()),
        "source_report_sha256": _sha256(SOURCE),
        "new_simulation_sessions": 0,
        "network_updates": 0,
        "maintenance_cells": cells,
        "mean_maximum_assistance_fraction_by_ability": by_ability,
        "persistent_low_exceeds_stable_maximum_assistance_fraction": persistent_exceeds_stable,
        "recurrence": {
            "count": len(recurrences),
            "pre_already_at_maximum_count": int(sum(
                np.isclose(row["pre_delta_k"], 1.2, atol=1e-12, rtol=0.0)
                for row in recurrences
            )),
            "post_reaches_maximum_count": int(sum(
                np.isclose(row["post_max_delta_k"], 1.2, atol=1e-12, rtol=0.0)
                for row in recurrences
            )),
            "increases_one_grid_step_count": int(sum(
                row["increase"] >= GRID_STEP - 1e-12 for row in recurrences
            )),
        },
        "corrected_interpretation": {
            "ability_distribution_sensitivity_present": (
                by_ability["0.2"] > by_ability["0.5"] > by_ability["0.8"]
            ),
            "participation_distribution_sensitivity_present": all(
                persistent_exceeds_stable.values()
            ),
            "median_only_personalization_gate_valid": False,
            "withdraw_deteriorate_restore_behavior_passed": False,
            "final_B_candidate": False,
        },
    }
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    value = run()
    print(json.dumps(value["corrected_interpretation"], indent=2))
