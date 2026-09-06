from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from v10_policy.real_robot_paper_recording_0811 import (
    IncrementalEventRows0811,
    IncrementalPaperRecorder0811,
    IncrementalPhysicalRows0811,
    RealRobotPaperSample,
    RealRobotPaperTrace0811,
    write_paper_sidecars,
)


def test_incremental_recorder_persists_rows_before_close_or_finalization(
    tmp_path: Path,
) -> None:
    primary = tmp_path / "interrupted.xlsx"
    recorder = IncrementalPaperRecorder0811(
        primary_path=primary,
        record_context={
            "record_key": "P01|visit-1|task|condition-D|trial-1",
            "participant_id": "P01",
            "task_id": "task",
            "trial_number": 1,
            "outer_condition": "D",
        },
        started_at="2026-08-12T12:00:00",
    )
    physical_rows = IncrementalPhysicalRows0811(recorder)
    event_rows = IncrementalEventRows0811(recorder)
    row = {
        "paper_sample_index": 0,
        "outer_decision_emitted": True,
        "outer_decision_index": 0,
        "outer_condition": "D",
    }

    physical_rows.append(row)
    event_rows.append(
        {
            "event_unix_time_s": 1.0,
            "event_monotonic_time_s": 2.0,
            "event_type": "forced_interruption_probe",
            "event_detail_json": "{}",
        }
    )

    # Deliberately inspect before close/finalization, which is the state left
    # behind when a process is terminated during collection.
    with recorder.physical_path.open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle))[0]["paper_sample_index"] == "0"
    with recorder.decision_path.open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle))[0]["outer_decision_index"] == "0"
    with recorder.event_path.open(encoding="utf-8", newline="") as handle:
        persisted_event = list(csv.DictReader(handle))[0]
    assert persisted_event["event_type"] == "forced_interruption_probe"
    assert persisted_event["record_key"] == "P01|visit-1|task|condition-D|trial-1"
    status = json.loads(recorder.status_path.read_text(encoding="utf-8"))
    assert status["status"] == "incomplete"
    assert not primary.exists()
    recorder.close()


def test_finalization_reuses_incremental_raw_traces_without_overwriting(
    tmp_path: Path,
) -> None:
    primary = tmp_path / "completed.xlsx"
    primary.write_bytes(b"placeholder")
    recorder = IncrementalPaperRecorder0811(
        primary_path=tmp_path / "raw_owner.xlsx",
        record_context={"record_key": "engineering|D"},
        started_at="2026-08-12T12:00:00",
    )
    trace = RealRobotPaperTrace0811(task_center_xy_m=(0.0, 0.0))
    rows = [trace.derive(_sample(0.0, 0.10, 0.05))]
    rows[0].update(
        {
            "record_key": "engineering|D",
            "outer_condition": "D",
            "outer_decision_emitted": True,
            "outer_decision_index": 0,
        }
    )
    physical_rows = IncrementalPhysicalRows0811(recorder)
    event_rows = IncrementalEventRows0811(recorder)
    physical_rows.append(rows[0])
    event_rows.append(
        {
            "event_unix_time_s": 1.0,
            "event_monotonic_time_s": 2.0,
            "event_type": "completed",
            "event_detail_json": "{}",
        }
    )
    recorder.close()
    hashes_before = {
        key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for key, path in recorder.trace_paths.items()
    }

    outputs = write_paper_sidecars(
        primary_path=primary,
        rows=physical_rows,
        decision_rows=[rows[0]],
        event_rows=event_rows,
        manifest_path=None,
        existing_trace_paths=recorder.trace_paths,
    )

    hashes_after = {
        key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for key, path in recorder.trace_paths.items()
    }
    assert hashes_after == hashes_before
    assert outputs["physical_trace"] == str(recorder.physical_path)
    assert Path(outputs["trial_summary"]).is_file()


def test_incremental_recorder_refuses_to_overwrite_existing_run(tmp_path: Path) -> None:
    primary = tmp_path / "duplicate.xlsx"
    first = IncrementalPaperRecorder0811(
        primary_path=primary,
        record_context={},
        started_at="2026-08-12T12:00:00",
    )
    with np.testing.assert_raises(FileExistsError):
        IncrementalPaperRecorder0811(
            primary_path=primary,
            record_context={},
            started_at="2026-08-12T12:00:01",
        )
    first.close()


def test_forced_process_exit_retains_incremental_rows(tmp_path: Path) -> None:
    primary = tmp_path / "forced_exit.xlsx"
    source_root = Path(__file__).resolve().parents[1] / "src"
    child_code = f"""
import os
import sys
sys.path.insert(0, {str(source_root)!r})
from v10_policy.real_robot_paper_recording_0811 import IncrementalPaperRecorder0811
recorder = IncrementalPaperRecorder0811(
    primary_path={str(primary)!r},
    record_context={{"record_key": "forced-exit"}},
    started_at="2026-08-12T12:00:00",
)
recorder.append_physical({{
    "paper_sample_index": 7,
    "outer_decision_emitted": True,
    "outer_decision_index": 3,
    "outer_condition": "D",
}})
recorder.append_event({{
    "event_unix_time_s": 1.0,
    "event_monotonic_time_s": 2.0,
    "event_type": "before_forced_exit",
    "event_detail_json": "{{}}",
}})
os._exit(23)
"""
    completed = subprocess.run([sys.executable, "-c", child_code], check=False)
    assert completed.returncode == 23

    base = primary.with_suffix("")
    with Path(f"{base}_physical_trace.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        assert list(csv.DictReader(handle))[0]["paper_sample_index"] == "7"
    with Path(f"{base}_decision_trace.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        assert list(csv.DictReader(handle))[0]["outer_decision_index"] == "3"
    with Path(f"{base}_events.csv").open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle))[0]["event_type"] == "before_forced_exit"
    status = json.loads(
        Path(f"{base}_run_status.json").read_text(encoding="utf-8")
    )
    assert status["status"] == "incomplete"


def _sample(t: float, target_x: float, endpoint_x: float) -> RealRobotPaperSample:
    return RealRobotPaperSample(
        unix_time_s=1_700_000_000.0 + t,
        monotonic_time_s=100.0 + t,
        target_xy_m=np.asarray([target_x, 0.0]),
        endpoint_xy_m=np.asarray([endpoint_x, 0.0]),
        endpoint_velocity_xy_mps=np.asarray([0.1, 0.0]),
        interaction_force_xy_n=np.asarray([2.0, 0.0]),
        robot_command_force_xy_n=np.asarray([3.0, 0.0]),
    )


def test_trace_records_power_work_signed_impulse_and_kinematics() -> None:
    trace = RealRobotPaperTrace0811(task_center_xy_m=(0.0, 0.0))
    first = trace.derive(_sample(0.0, 0.10, 0.05))
    second = trace.derive(_sample(0.02, 0.102, 0.052))

    assert first["paper_sample_dt_s"] == 0.0
    assert np.isclose(second["paper_sample_dt_s"], 0.02)
    assert np.isclose(second["tracking_error_m"], 0.05)
    assert np.isclose(second["target_velocity_x_mps"], 0.1)
    assert np.isclose(second["interaction_raw_power_w"], 0.2)
    assert np.isclose(second["robot_command_raw_power_w"], 0.3)
    assert np.isclose(second["interaction_positive_work_increment_j"], 0.004)
    assert np.isclose(second["robot_positive_work_increment_j"], 0.006)
    assert np.isclose(second["interaction_share_of_positive_motion_support"], 0.4)
    assert np.isclose(
        second["cumulative_interaction_normal_positive_impulse_n_s"], 0.04
    )
    assert np.isclose(second["cumulative_robot_normal_positive_impulse_n_s"], 0.06)
    np.testing.assert_allclose(
        [second["task_normal_unit_x"], second["task_normal_unit_y"]],
        [1.0, 0.0],
    )


def test_sidecars_preserve_physical_decision_event_and_hash_inventory(
    tmp_path: Path,
) -> None:
    primary = tmp_path / "trial.xlsx"
    primary.write_bytes(b"placeholder")
    manifest = tmp_path / "trial_manifest.json"
    manifest.write_text('{"status":"test"}\n', encoding="utf-8")
    gaze_audit = tmp_path / "trial_gaze_input_audit.json"
    gaze_audit.write_text('{"status":"test"}\n', encoding="utf-8")
    trace = RealRobotPaperTrace0811(task_center_xy_m=(0.0, 0.0))
    rows = [trace.derive(_sample(0.0, 0.10, 0.05)), trace.derive(_sample(0.02, 0.102, 0.052))]
    for row in rows:
        row.update(
            {
                "record_key": "P01|visit-1|circle-mgs|condition-A|trial-1",
                "participant_id": "P01",
                "visit_number": 1,
                "task_id": "circle-mgs",
                "outer_condition": "A",
                "trial_number": 1,
            }
        )
    rows[1]["outer_decision_emitted"] = True
    decision_rows = [rows[1]]
    event_rows = [
        {
            "event_unix_time_s": 1_700_000_000.02,
            "event_monotonic_time_s": 100.02,
            "event_type": "test_event",
            "event_detail_json": "{}",
        }
    ]

    outputs = write_paper_sidecars(
        primary_path=primary,
        rows=rows,
        decision_rows=decision_rows,
        event_rows=event_rows,
        manifest_path=manifest,
        extra_artifact_paths=[gaze_audit],
    )

    summary = json.loads(Path(outputs["trial_summary"]).read_text(encoding="utf-8"))
    assert summary["record_key"] == "P01|visit-1|circle-mgs|condition-A|trial-1"
    assert summary["participant_id"] == "P01"
    assert summary["task_id"] == "circle-mgs"
    assert summary["trial_number"] == 1
    assert summary["trials"][0]["record_key"] == summary["record_key"]

    for path in outputs.values():
        assert Path(path).is_file()
    inventory = json.loads(Path(outputs["inventory"]).read_text(encoding="utf-8"))
    assert str(gaze_audit.resolve()) in {item["path"] for item in inventory["files"]}
    for item in inventory["files"]:
        path = Path(item["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
    summary = json.loads(Path(outputs["trial_summary"]).read_text(encoding="utf-8"))
    assert summary["sample_count"] == 2
    assert np.isclose(summary["robot_positive_work_j"], 0.006)
    assert np.isclose(summary["participant_share_of_positive_motion_support"], 0.4)
    assert summary["trial_count"] == 1
    with Path(outputs["decision_trace"]).open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 1
