"""Rank predeclared position and force metrics by strict A-vs-B/C/D wins."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPORT = Path(
    r"D:\RL\v10_independent\reports\V10_FORMAL_P01_P08_N8_ANALYSIS_0828.json"
)
OUTPUT = Path(
    r"D:\RL\v10_independent\reports\V10_FORMAL_P01_P08_N8_POSITION_FORCE_CANDIDATE_SCAN_0828.json"
)
PARTICIPANTS = [f"P{i:02d}" for i in range(1, 9)]
CONDITIONS = ["A", "B", "C", "D"]
POSITION_NAMES = {"E50_mm", "E90_mm", "Q20"}
FORCE_NAMES = {
    "participant_impulse_n_s",
    "participant_useful_force_n",
    "participant_positive_work_j",
    "participant_positive_power_w",
    "robot_support_impulse_n_s",
    "robot_support_force_n",
    "robot_positive_work_j",
    "robot_positive_power_w",
    "participant_support_share",
}


def exact_sign_flip_p(values: np.ndarray) -> float:
    observed = abs(float(np.mean(values)))
    permuted = [
        abs(float(np.mean(values * np.asarray(signs))))
        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
    ]
    return float(np.mean(np.asarray(permuted) >= observed - 1e-12))


def add_flat_table(
    destination: list[dict[str, object]],
    rows: list[dict[str, object]],
    source: str,
) -> None:
    for row in rows:
        for metric in sorted((POSITION_NAMES | FORCE_NAMES) & row.keys()):
            value = row.get(metric)
            if value is None:
                continue
            destination.append(
                {
                    "participant": row["participant"],
                    "condition": row["condition"],
                    "candidate": f"{source}/{metric}",
                    "domain": "position" if metric in POSITION_NAMES else "force",
                    "value": float(value),
                }
            )


def main() -> None:
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    records: list[dict[str, object]] = []
    add_flat_table(records, data["whole_session_rows"], "whole_session")
    add_flat_table(records, data["qualified_after_15s_rows"], "qualified_after_15s")
    add_flat_table(records, data["mechanical_event_change_rows"], "M_during_minus_before")

    visual = data["participant_visual_event_aggregates"]
    for participant in PARTICIPANTS:
        for condition in CONDITIONS:
            trial = visual[participant][condition]
            for code in ("G", "S", "G_minus_S"):
                for window, metrics in trial[code]["windows"].items():
                    for metric, value in metrics.items():
                        if metric not in POSITION_NAMES | FORCE_NAMES or value is None:
                            continue
                        records.append(
                            {
                                "participant": participant,
                                "condition": condition,
                                "candidate": f"{code}_{window}_change/{metric}",
                                "domain": (
                                    "position" if metric in POSITION_NAMES else "force"
                                ),
                                "value": float(value),
                            }
                        )

    frame = pd.DataFrame(records)
    ranked = []
    for candidate, subset in frame.groupby("candidate"):
        if len(subset) != 32 or not np.isfinite(subset.value).all():
            continue
        matrix = subset.pivot(index="participant", columns="condition", values="value")
        matrix = matrix.loc[PARTICIPANTS, CONDITIONS]
        high = int((matrix.A > matrix[["B", "C", "D"]].max(axis=1)).sum())
        low = int((matrix.A < matrix[["B", "C", "D"]].min(axis=1)).sum())
        item = {
            "candidate": candidate,
            "domain": str(subset.domain.iloc[0]),
            "A_strict_highest_count": high,
            "A_strict_lowest_count": low,
            "means": {condition: float(matrix[condition].mean()) for condition in CONDITIONS},
        }
        for comparator in CONDITIONS[1:]:
            differences = (matrix.A - matrix[comparator]).to_numpy(float)
            item[f"A_minus_{comparator}_mean"] = float(np.mean(differences))
            item[f"A_minus_{comparator}_exact_p"] = exact_sign_flip_p(differences)
        ranked.append(item)
    ranked.sort(
        key=lambda item: (
            max(item["A_strict_highest_count"], item["A_strict_lowest_count"]),
            -min(
                item["A_minus_B_exact_p"],
                item["A_minus_C_exact_p"],
                item["A_minus_D_exact_p"],
            ),
        ),
        reverse=True,
    )
    OUTPUT.write_text(
        json.dumps({"candidates": ranked}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = pd.DataFrame(ranked)
    for domain in ("position", "force"):
        print(f"[{domain}]")
        print(
            report.loc[report.domain.eq(domain), [
                "candidate",
                "A_strict_highest_count",
                "A_strict_lowest_count",
                "A_minus_B_exact_p",
                "A_minus_C_exact_p",
                "A_minus_D_exact_p",
            ]]
            .head(20)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
