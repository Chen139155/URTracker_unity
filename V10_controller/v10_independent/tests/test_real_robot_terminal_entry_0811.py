import argparse
import json
from datetime import datetime

import pytest

from v10_policy.real_robot_terminal_entry_0811 import (
    TerminalEntryCancelled0811,
    build_terminal_overrides_0811,
    interactive_entry_requested_0811,
    next_attempt_number_0811,
    parse_with_optional_terminal_dialogue_0811,
    select_latest_complete_attempts_0811,
)


def _answers(*values):
    iterator = iter(values)
    return lambda _prompt: next(iterator)


@pytest.mark.parametrize(
    ("condition_answer", "condition"),
    [("1", "A"), ("2", "B"), ("3", "C"), ("4", "D")],
)
def test_commissioning_dialogue_derives_all_metadata(
    condition_answer, condition, tmp_path
):
    result = build_terminal_overrides_0811(
        input_fn=_answers("1", "1", condition_answer, "CC", ""),
        output_fn=lambda _message: None,
        now=datetime(2026, 8, 12, 18, 2, 3, 456789),
        data_records_path=tmp_path,
    )

    assert result["outer_condition"] == condition
    assert result["outer_mode"] == "shadow"
    assert result["experiment_protocol"] == "none"
    assert result["participant_id"] == "ENG-CC"
    assert result["participant_initials"] == "CC"
    assert result["task_id"] == "stage4-circle"
    assert result["trial_number"] == 1
    assert result["attempt_number"] == 1
    assert result["robot_calibration_id"] == "stage3-20260812-130937"
    assert result["gaze_calibration_id"] == "tobii-20260812"
    assert result["run_tag"] == f"stage4-{condition.lower()}-shadow-20260812-180203-456789"


def test_active_commissioning_uses_stage5_without_extra_questions(tmp_path):
    result = build_terminal_overrides_0811(
        input_fn=_answers("commissioning", "active", "A", "CC", ""),
        output_fn=lambda _message: None,
        now=datetime(2026, 8, 12, 18, 3, 4),
        data_records_path=tmp_path,
    )

    assert result["outer_mode"] == "active"
    assert result["task_id"] == "stage5-circle"
    assert result["run_tag"].startswith("stage5-a-active-")


def test_formal_dialogue_loads_frozen_fields_instead_of_prompting_for_them(tmp_path):
    allocation_path = tmp_path / "allocations.json"
    allocation_path.write_text(
        json.dumps(
            {
                "trials": [
                    {
                        "participant_id": "P01",
                        "visit_number": 1,
                        "trial_number": 1,
                        "outer_condition": "C",
                        "williams_sequence": "3",
                        "experiment_position": 1,
                        "controller_blind_code": "X2",
                        "start_quadrant": "+y",
                        "event_order": "GMSGS",
                        "gaze_marker_direction": "left",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = build_terminal_overrides_0811(
        input_fn=_answers("2", "3", "1", "CC", ""),
        output_fn=lambda _message: None,
        now=datetime(2026, 8, 13, 9, 0, 0),
        formal_allocation_path=allocation_path,
        data_records_path=tmp_path,
    )

    assert result["experiment_protocol"] == "paper-180"
    assert result["outer_mode"] == "active"
    assert result["participant_id"] == "P01"
    assert result["participant_initials"] == "CC"
    assert result["visit_number"] == 1
    assert result["trial_number"] == 1
    assert result["attempt_number"] == 1
    assert result["outer_condition"] == "C"
    assert result["event_order"] == "GMSGS"
    assert result["start_quadrant"] == "+y"
    assert result["williams_sequence"] == "3"
    assert result["experiment_position"] == 1
    assert result["controller_blind_code"] == "X2"
    assert result["gaze_marker_direction"] == "left"


def test_formal_dialogue_normalizes_numeric_participant_id(tmp_path):
    allocation_path = tmp_path / "allocations.json"
    allocation_path.write_text(
        json.dumps(
            {
                "trials": [
                    {
                        "participant_id": "P08",
                        "visit_number": 1,
                        "trial_number": 1,
                        "outer_condition": "D",
                        "williams_sequence": "W4-DACB",
                        "experiment_position": 1,
                        "controller_blind_code": "X4",
                        "start_quadrant": "2",
                        "event_order": "SGSGM",
                        "gaze_marker_direction": "auto",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result = build_terminal_overrides_0811(
        input_fn=_answers("2", "4", "8", "CC", ""),
        output_fn=lambda _message: None,
        formal_allocation_path=allocation_path,
        data_records_path=tmp_path,
    )
    assert result["participant_id"] == "P08"


def test_formal_dialogue_stops_before_identity_questions_without_frozen_table(tmp_path):
    prompts = []

    def input_fn(prompt):
        prompts.append(prompt)
        return iter(["1", "2", "2"]).__next__()

    answers = iter(["2", "1"])
    with pytest.raises(TerminalEntryCancelled0811, match="分配表尚未冻结"):
        build_terminal_overrides_0811(
            input_fn=lambda prompt: (prompts.append(prompt), next(answers))[1],
            output_fn=lambda _message: None,
            formal_allocation_path=tmp_path / "missing.json",
        )
    assert not any("参与者" in prompt for prompt in prompts)
    assert not any("运行模式" in prompt for prompt in prompts)


def test_explicit_arguments_bypass_dialogue_unchanged():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-condition", default="off")
    parser.add_argument("--outer-mode", default="shadow")

    args = parse_with_optional_terminal_dialogue_0811(
        parser,
        ["main_test_0811.py", "--outer-condition", "B", "--outer-mode", "active"],
        input_fn=lambda _prompt: pytest.fail("dialogue must not run for explicit arguments"),
    )

    assert args.outer_condition == "B"
    assert args.outer_mode == "active"
    assert interactive_entry_requested_0811(["main_test_0811.py"])
    assert not interactive_entry_requested_0811(["main_test_0811.py", "--help"])


def _write_status(path, *, status, attempt, override="", participant="P01"):
    payload = {
        "status": status,
        "record_context": {
            "participant_id": participant,
            "visit_number": 1,
            "task_id": "gs2m-phase-circle",
            "outer_condition": "A",
            "trial_number": 1,
            "attempt_number": attempt,
            "analysis_selection_override": override,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_attempt_number_increments_across_complete_and_incomplete_runs(tmp_path):
    _write_status(
        tmp_path / "experiment_data_old_run_status.json", status="complete", attempt=1
    )
    _write_status(
        tmp_path / "experiment_data_new_run_status.json", status="incomplete", attempt=2
    )
    assert next_attempt_number_0811(
        tmp_path,
        participant_id="P01",
        visit_number=1,
        task_id="gs2m-phase-circle",
        trial_number=1,
        condition="A",
    ) == (3, 2)


def test_latest_complete_attempt_is_default_analysis_record(tmp_path):
    _write_status(
        tmp_path / "experiment_data_a1_run_status.json", status="complete", attempt=1
    )
    _write_status(
        tmp_path / "experiment_data_a2_run_status.json", status="complete", attempt=2
    )
    _write_status(
        tmp_path / "experiment_data_a3_run_status.json", status="incomplete", attempt=3
    )
    selected = select_latest_complete_attempts_0811(tmp_path)
    assert len(selected) == 1
    assert next(iter(selected.values()))["attempt_number"] == 2


def test_excluded_complete_attempt_does_not_replace_default_record(tmp_path):
    _write_status(
        tmp_path / "experiment_data_a1_run_status.json", status="complete", attempt=1
    )
    _write_status(
        tmp_path / "experiment_data_a2_run_status.json",
        status="complete",
        attempt=2,
        override="exclude",
    )
    selected = select_latest_complete_attempts_0811(tmp_path)
    assert next(iter(selected.values()))["attempt_number"] == 1
