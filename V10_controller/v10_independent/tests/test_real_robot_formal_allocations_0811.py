from __future__ import annotations

from collections import Counter
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALLOCATION_PATH = ROOT / "configs" / "real_robot_formal_allocations_0811.json"
EXPECTED_ORDERS = {
    "GMSGS",
    "GSGMS",
    "GSGSM",
    "GSMSG",
    "MGSGS",
    "SGSGM",
    "SGSMG",
    "SMGSG",
}
EXPECTED_WILLIAMS = {
    "P01": "ABDC",
    "P02": "BCAD",
    "P03": "CDBA",
    "P04": "DACB",
    "P05": "ABDC",
    "P06": "BCAD",
    "P07": "CDBA",
    "P08": "DACB",
}


def test_formal_allocation_is_balanced_for_all_controllers() -> None:
    payload = json.loads(ALLOCATION_PATH.read_text(encoding="utf-8"))
    rows = payload["trials"]
    assert payload["participant_count"] == 8
    assert payload["analysis_selection_policy"] == "latest_complete_attempt_unless_excluded"
    assert len(rows) == 32

    for row in rows:
        order = row["event_order"]
        assert len(order) == 5
        assert Counter(order) == Counter({"G": 2, "S": 2, "M": 1})
        assert row["visit_number"] == 1
        assert row["trial_number"] == 1
        assert row["gaze_marker_direction"] == "auto"

    for condition in "ABCD":
        condition_rows = [row for row in rows if row["outer_condition"] == condition]
        assert {row["event_order"] for row in condition_rows} == EXPECTED_ORDERS
        assert Counter(str(row["start_quadrant"]) for row in condition_rows) == {
            "0": 2,
            "1": 2,
            "2": 2,
            "3": 2,
        }
        assert Counter(row["experiment_position"] for row in condition_rows) == {
            1: 2,
            2: 2,
            3: 2,
            4: 2,
        }


def test_williams_order_matches_each_participant() -> None:
    rows = json.loads(ALLOCATION_PATH.read_text(encoding="utf-8"))["trials"]
    for participant, expected in EXPECTED_WILLIAMS.items():
        participant_rows = sorted(
            (row for row in rows if row["participant_id"] == participant),
            key=lambda row: row["experiment_position"],
        )
        assert [row["experiment_position"] for row in participant_rows] == [1, 2, 3, 4]
        assert "".join(row["outer_condition"] for row in participant_rows) == expected
