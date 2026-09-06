from __future__ import annotations

import json
from pathlib import Path


REPORT = Path(r"D:/RL/v10_independent/reports/V10_FORMAL_P01_P06_N6_ANALYSIS_0819.json")


def metric(d: dict, block: str, comp: str, name: str) -> dict:
    return d[block][comp][name]


def count_positive(values: list[float]) -> int:
    return sum(1 for v in values if v > 0)


def count_negative(values: list[float]) -> int:
    return sum(1 for v in values if v < 0)


def show(label: str, m: dict, direction: str = "positive") -> None:
    vals = [float(v) for v in m["differences"]]
    cnt = count_positive(vals) if direction == "positive" else count_negative(vals)
    print(label)
    print("  mean", m.get("mean_difference"))
    print("  dz", m.get("cohens_dz"))
    print("  p", m.get("exact_sign_flip_p_two_sided"))
    print("  favorable_count", cnt, "/", len(vals))
    print("  vals", vals)


def main() -> None:
    d = json.loads(REPORT.read_text(encoding="utf-8"))
    pairs = [
        ("AD whole participant impulse", "whole_session_comparisons", "A_minus_D", "participant_impulse_n_s", "positive"),
        ("AD whole participant work", "whole_session_comparisons", "A_minus_D", "participant_positive_work_j", "positive"),
        ("AD whole robot impulse", "whole_session_comparisons", "A_minus_D", "robot_support_impulse_n_s", "positive"),
        ("AD whole E50", "whole_session_comparisons", "A_minus_D", "E50_mm", "negative"),
        ("AD whole Q20", "whole_session_comparisons", "A_minus_D", "Q20", "positive"),
        ("AD whole AUC20", "whole_session_comparisons", "A_minus_D", "AUC20_s", "negative"),
        ("AC whole participant impulse", "whole_session_comparisons", "A_minus_C", "participant_impulse_n_s", "positive"),
        ("AC whole participant work", "whole_session_comparisons", "A_minus_C", "participant_positive_work_j", "positive"),
        ("AC qualified participant force", "qualified_after_15s_comparisons", "A_minus_C", "participant_useful_force_n", "positive"),
        ("AC qualified robot force", "qualified_after_15s_comparisons", "A_minus_C", "robot_support_force_n", "positive"),
        ("AC qualified participant share", "qualified_after_15s_comparisons", "A_minus_C", "participant_support_share", "positive"),
        ("AB M participant force", "mechanical_event_comparisons", "A_minus_B", "participant_useful_force_n", "positive"),
        ("AB M participant power", "mechanical_event_comparisons", "A_minus_B", "participant_positive_power_w", "positive"),
        ("AB M robot force", "mechanical_event_comparisons", "A_minus_B", "robot_support_force_n", "positive"),
        ("AB M E50", "mechanical_event_comparisons", "A_minus_B", "E50_mm", "negative"),
        ("AB M Q20", "mechanical_event_comparisons", "A_minus_B", "Q20", "positive"),
    ]
    for label, block, comp, name, direction in pairs:
        show(label, metric(d, block, comp, name), direction)


if __name__ == "__main__":
    main()
