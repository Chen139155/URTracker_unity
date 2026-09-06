#!/usr/bin/env python3
"""Passive stage-2 planar force-sign commissioning for the 0811 runtime."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
V10_SRC = REPO_ROOT / "v10_independent" / "src"
for path in (str(REPO_ROOT), str(V10_SRC), str(HERE / "UR5_admittance")):
    if path not in sys.path:
        sys.path.insert(0, path)

from data_paths import data_record_path
from UR5_admittance.RL_admittance_test_0811 import (  # noqa: E402
    PassiveStationaryRecorder0811,
    RTDE_PAPER_RECORDING_CONFIG_0811,
)
import URBasic  # noqa: E402


DIRECTIONS = (
    ("+x", 0, 1.0),
    ("-x", 0, -1.0),
    ("+y", 1, 1.0),
    ("-y", 1, -1.0),
)
TRIGGER_FORCE_N = 1.0
RELEASE_FORCE_N = 0.5
PROTECTION_FORCE_N = 30.0
CAPTURE_SECONDS = 1.0
SAMPLE_WAIT_SECONDS = 2.0
PLANAR_SELECTION_VECTOR = [1, 1, 0, 0, 0, 0]
ZERO_WRENCH = [0.0] * 6
FORCE_MODE_LIMITS = [0.1, 0.1, 0.05, 0.1, 0.1, 0.1]
APPROVED_START_POSE = np.asarray([
    0.5084145643104601,
    -0.06682487831959133,
    0.1663916549181313,
    0.13337828199005158,
    3.1233095359814933,
    0.025942332499772965,
])
START_TRANSLATION_TOLERANCE_M = 0.001
START_ROTATION_VECTOR_TOLERANCE_RAD = 0.01


class Stage2OperatorUI:
    """Responsive operator UI; robot work runs outside Tk's event thread."""

    def __init__(self, acknowledge_event: threading.Event, abort_event: threading.Event) -> None:
        self.acknowledge_event = acknowledge_event
        self.abort_event = abort_event
        self.root = tk.Tk()
        self.root.title("Stage 2 Planar Force Sign")
        self.root.attributes("-topmost", True)
        self.root.geometry("640x300+80+80")
        self.root.protocol("WM_DELETE_WINDOW", self.abort)
        self.heading = tk.Label(
            self.root,
            text="",
            font=("Microsoft YaHei UI", 24, "bold"),
            pady=28,
        )
        self.heading.pack(fill="x")
        self.detail = tk.Label(
            self.root,
            text="",
            font=("Microsoft YaHei UI", 15),
            wraplength=560,
            justify="center",
        )
        self.detail.pack(fill="both", expand=True, padx=30)
        self.button = tk.Button(
            self.root,
            text="Continue",
            font=("Microsoft YaHei UI", 14, "bold"),
            width=18,
            command=self.acknowledge,
        )
        self.button.pack(pady=22)
        self.abort_button = tk.Button(
            self.root,
            text="Abort and lock robot",
            font=("Microsoft YaHei UI", 11),
            command=self.abort,
        )
        self.abort_button.pack(pady=(0, 12))

    def acknowledge(self) -> None:
        self.button.configure(state="disabled")
        self.acknowledge_event.set()

    def abort(self) -> None:
        self.abort_event.set()
        self.heading.configure(text="Stopping")
        self.detail.configure(text="Ending planar force mode and locking the robot...")
        self.button.configure(state="disabled")
        self.abort_button.configure(state="disabled")

    def prompt(self, heading: str, detail: str, button_text: str) -> None:
        self.acknowledge_event.clear()
        self.heading.configure(text=heading)
        self.detail.configure(text=detail)
        self.button.configure(text=button_text, state="normal")

    def show_capture(self, label: str) -> None:
        self.heading.configure(text=f"Push gently toward {label.upper()}")
        self.detail.configure(text="Hold the light push. Recording starts automatically.")
        self.button.configure(text="Waiting for force", state="disabled")

    def show_captured(self, label: str) -> None:
        self.heading.configure(text=f"{label.upper()} captured")
        self.detail.configure(text="Release the endpoint. Preparing the next direction.")

    def show_error(self, message: str) -> None:
        self.heading.configure(text="Stage 2 stopped")
        self.detail.configure(text=message)
        self.button.configure(state="disabled")

    def finish(self) -> None:
        self.root.quit()

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass


class ProgrammaticPlanarCompliance0812:
    """Open only base-frame X/Y compliance without a second RTDE connection."""

    def __init__(self, robot_model) -> None:
        self.robotConnector = type("PlanarComplianceConnector", (), {})()
        self.robotConnector.RobotModel = robot_model
        self.robotConnector.RealTimeClient = URBasic.realTimeClient.RealTimeClient(
            robot_model
        )

    def waitRobotIdleOrStopFlag(self) -> None:
        URBasic.urScript.UrScript.waitRobotIdleOrStopFlag(self)

    def enter(self) -> None:
        URBasic.urScript.UrScript.force_mode(
            self,
            task_frame=[0.0] * 6,
            selection_vector=PLANAR_SELECTION_VECTOR,
            wrench=ZERO_WRENCH,
            f_type=2,
            limits=FORCE_MODE_LIMITS,
            wait=False,
        )

    def exit(self) -> None:
        URBasic.urScript.UrScript.end_force_mode(self, wait=False)

    def close(self) -> None:
        self.robotConnector.RealTimeClient.Disconnect()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def planar_force(row: dict) -> tuple[float, float, float]:
    fx = float(row["Hex_x"])
    fy = float(row["Hex_y"])
    return fx, fy, math.hypot(fx, fy)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--robot-calibration-id", required=True)
    args = parser.parse_args()

    data_q: queue.Queue = queue.Queue(maxsize=10)
    recorder = PassiveStationaryRecorder0811(
        desired_pose=np.zeros(6),
        rtde_conf_filename=RTDE_PAPER_RECORDING_CONFIG_0811,
    )
    recorder.start(queue.Queue(), data_q, queue.Queue())

    all_rows: list[dict] = []
    events: list[dict] = []
    summaries: list[dict] = []
    stop_reason = None
    started_at = dt.datetime.now().astimezone().isoformat()
    planar_mode = None
    planar_mode_entered = False
    planar_mode_exit_ok = False
    acknowledge_event = threading.Event()
    abort_event = threading.Event()
    worker_done = threading.Event()
    operator_ui = Stage2OperatorUI(acknowledge_event, abort_event)

    def next_row() -> dict:
        row = data_q.get(timeout=SAMPLE_WAIT_SECONDS)
        all_rows.append(dict(row))
        fx, fy, force_norm = planar_force(row)
        if force_norm >= PROTECTION_FORCE_N:
            raise RuntimeError(
                f"planar force protection reached: {force_norm:.3f} N"
            )
        return row

    def wait_for_operator_ack() -> None:
        while not acknowledge_event.wait(timeout=0.05):
            if abort_event.is_set():
                raise KeyboardInterrupt("operator aborted Stage 2")

    def ui_call(callback, *args) -> None:
        operator_ui.root.after(0, callback, *args)

    def run_stage2() -> None:
        nonlocal stop_reason, planar_mode, planar_mode_entered, planar_mode_exit_ok
        try:
            first = next_row()
            actual_pose = np.asarray(
                [first[name] for name in (
                    "pose_x", "pose_y", "pose_z", "pose_rx", "pose_ry", "pose_rz"
                )],
                dtype=float,
            )
            translation_error = float(np.linalg.norm(actual_pose[:3] - APPROVED_START_POSE[:3]))
            rotation_error = float(np.linalg.norm(actual_pose[3:] - APPROVED_START_POSE[3:]))
            if translation_error > START_TRANSLATION_TOLERANCE_M:
                raise RuntimeError(f"start translation error {translation_error * 1000:.3f} mm")
            if rotation_error > START_ROTATION_VECTOR_TOLERANCE_RAD:
                raise RuntimeError(f"start rotation-vector error {rotation_error:.5f} rad")
            print("STAGE2_READY pose=" + json.dumps(actual_pose.tolist()), flush=True)

            planar_mode = ProgrammaticPlanarCompliance0812(recorder.robotModel)
            planar_mode.enter()
            planar_mode_entered = True
            print("STAGE2_PLANAR_MODE_ENTERED", flush=True)

            ui_call(
                operator_ui.prompt,
                "XY-only movement enabled",
                "Z and tool orientation remain constrained. Gently move only in the XY plane, then confirm.",
                "XY movement confirmed",
            )
            wait_for_operator_ack()
            events.append({
                "event": "operator_confirmed_xy_mobility",
                "monotonic_time_s": time.perf_counter(),
            })

            for label, axis, expected_sign in DIRECTIONS:
                while planar_force(next_row())[2] > RELEASE_FORCE_N:
                    if abort_event.is_set():
                        raise KeyboardInterrupt("operator aborted Stage 2")
                ui_call(
                    operator_ui.prompt,
                    f"Prepare {label.upper()}",
                    f"Next, gently push the endpoint toward {label.upper()}.",
                    "Start this direction",
                )
                wait_for_operator_ack()
                ui_call(operator_ui.show_capture, label)
                print(f"PUSH_NOW {label}", flush=True)
                prompt_s = time.perf_counter()
                trigger_row = None
                while trigger_row is None:
                    if abort_event.is_set():
                        raise KeyboardInterrupt("operator aborted Stage 2")
                    row = next_row()
                    if planar_force(row)[2] >= TRIGGER_FORCE_N:
                        trigger_row = row

                capture_started_s = time.perf_counter()
                capture_rows = [trigger_row]
                while time.perf_counter() - capture_started_s < CAPTURE_SECONDS:
                    if abort_event.is_set():
                        raise KeyboardInterrupt("operator aborted Stage 2")
                    capture_rows.append(next_row())

                for row in capture_rows:
                    row["stage2_expected_push_direction"] = label
                axis_name = "Hex_x" if axis == 0 else "Hex_y"
                axis_values = [float(row[axis_name]) for row in capture_rows]
                dominant = max(axis_values, key=abs)
                pose_start = np.asarray(
                    [capture_rows[0][name] for name in ("pose_x", "pose_y")], dtype=float
                )
                pose_end = np.asarray(
                    [capture_rows[-1][name] for name in ("pose_x", "pose_y")], dtype=float
                )
                displacement = pose_end - pose_start
                summary = {
                    "direction": label,
                    "expected_axis": "x" if axis == 0 else "y",
                    "operator_declared_sign": expected_sign,
                    "dominant_sensor_axis_force_n": dominant,
                    "sensor_sign_matches_operator_label": bool(
                        math.copysign(1.0, dominant) == expected_sign
                    ),
                    "peak_planar_force_n": max(planar_force(row)[2] for row in capture_rows),
                    "endpoint_displacement_x_m": float(displacement[0]),
                    "endpoint_displacement_y_m": float(displacement[1]),
                    "capture_samples": len(capture_rows),
                    "prompt_to_trigger_s": capture_started_s - prompt_s,
                }
                summaries.append(summary)
                events.append({
                    "event": "direction_capture",
                    "monotonic_time_s": capture_started_s,
                    **summary,
                })
                print("CAPTURED " + json.dumps(summary, ensure_ascii=True), flush=True)
                ui_call(operator_ui.show_captured, label)
            stop_reason = "stage2_four_directions_complete"
        except KeyboardInterrupt as exc:
            stop_reason = f"stage2_stopped:KeyboardInterrupt:{exc}"
            print(stop_reason, flush=True)
        except Exception as exc:
            stop_reason = f"stage2_stopped:{type(exc).__name__}:{exc}"
            print(stop_reason, flush=True)
            ui_call(operator_ui.show_error, str(exc))
        finally:
            if planar_mode_entered and planar_mode is not None:
                try:
                    planar_mode.exit()
                    planar_mode_exit_ok = True
                    print("STAGE2_PLANAR_MODE_EXITED", flush=True)
                except Exception as exc:
                    stop_reason = f"{stop_reason};planar_mode_exit_failed:{type(exc).__name__}:{exc}"
                    print(stop_reason, flush=True)
            if planar_mode is not None:
                try:
                    planar_mode.close()
                except Exception:
                    pass
            recorder.stop()
            worker_done.set()
            ui_call(operator_ui.finish)

    worker = threading.Thread(target=run_stage2, daemon=False)
    worker.start()
    try:
        operator_ui.root.mainloop()
    finally:
        if not worker_done.is_set():
            abort_event.set()
        worker.join(timeout=5.0)
        if worker.is_alive():
            raise RuntimeError("Stage-2 worker did not complete robot-mode cleanup")
        operator_ui.close()

    if not planar_mode_exit_ok and planar_mode_entered:
        try:
            if planar_mode is not None:
                planar_mode.exit()
                planar_mode_exit_ok = True
        except Exception as exc:
            stop_reason = f"{stop_reason};final_planar_mode_exit_failed:{type(exc).__name__}:{exc}"

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(data_record_path(f"stage2_force_sign_{timestamp}"))
    trace_path = Path(f"{base}_trace.csv")
    report_path = Path(f"{base}_report.json")
    write_csv(trace_path, all_rows)
    report = {
        "schema": "v10-stage2-force-sign-0812",
        "run_tag": args.run_tag,
        "robot_calibration_id": args.robot_calibration_id,
        "started_at": started_at,
        "ended_at": dt.datetime.now().astimezone().isoformat(),
        "stop_reason": stop_reason,
        "direction_order": [item[0] for item in DIRECTIONS],
        "trigger_force_n": TRIGGER_FORCE_N,
        "release_force_n": RELEASE_FORCE_N,
        "protection_force_n": PROTECTION_FORCE_N,
        "capture_seconds": CAPTURE_SECONDS,
        "z_force_channel": "known_damaged_not_used",
        "robot_command_api_used": True,
        "robot_command_scope": ["xy_only_force_mode_zero_wrench", "end_force_mode"],
        "selection_vector": PLANAR_SELECTION_VECTOR,
        "zero_wrench": ZERO_WRENCH,
        "force_mode_limits": FORCE_MODE_LIMITS,
        "planar_mode_entered": planar_mode_entered,
        "planar_mode_exit_ok": planar_mode_exit_ok,
        "summaries": summaries,
        "events": events,
        "trace_path": str(trace_path.resolve()),
        "trace_sha256": sha256(trace_path),
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"STAGE2_REPORT {report_path.resolve()}", flush=True)
    return 0 if stop_reason == "stage2_four_directions_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
