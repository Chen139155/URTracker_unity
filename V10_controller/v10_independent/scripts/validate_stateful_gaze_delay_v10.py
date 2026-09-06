"""Validate the selected stateful gaze reaction delay on independent seeds."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from screen_stateful_gaze_delay_v10 import (  # noqa: E402
    REAL_RESPONSE_INTERVAL,
    REAL_RESPONSE_MEAN,
    _bootstrap_mean_interval,
    _paired_metrics,
    _run_trial,
)
from v10_env.config import V10EnvConfig  # noqa: E402


TRIALS = 32
EPISODE_SECONDS = 25.0
SEED_START = 20271001


def _summarize(values: np.ndarray, *, seed: int) -> dict[str, object]:
    return {
        "mean": float(np.mean(values)),
        "trial_bootstrap_95_interval": _bootstrap_mean_interval(
            values,
            seed=seed,
        ),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "trials": int(len(values)),
    }


def main() -> None:
    screen_path = ROOT / "reports" / "E0_STATEFUL_GAZE_DELAY_SCREEN.json"
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    selected = screen["selected_candidate_delay_seconds"]
    if selected is None:
        raise RuntimeError("stateful delay screen contains no eligible candidate")

    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    candidate = replace(
        base,
        episode_seconds=EPISODE_SECONDS,
        gaze=replace(base.gaze, recovery_withdrawal_gain=0.0),
        visual_motor=replace(
            base.visual_motor,
            enabled=True,
            mode="gaze_state_delay_v2",
            event_reaction_delay_seconds=float(selected),
            motor_disturbance_std_n=0.0,
        ),
    )
    control = replace(
        candidate,
        visual_motor=replace(candidate.visual_motor, enabled=False),
    )
    rows = []
    for trial in range(TRIALS):
        seed = SEED_START + trial
        print(f"[{trial + 1:02d}/{TRIALS:02d}] paired seed {seed}", flush=True)
        rows.append(
            _paired_metrics(
                _run_trial(candidate, seed=seed),
                _run_trial(control, seed=seed),
                outer_dt_seconds=candidate.outer_dt,
                trajectory_radius_m=candidate.trajectory.radius_m,
            )
        )

    summaries = {
        name: _summarize(
            np.asarray([row[name] for row in rows], dtype=np.float64),
            seed=20272001 + index,
        )
        for index, name in enumerate(rows[0])
    }
    response = summaries["event_tangential_change_0_5s_radius_fraction"]
    response_interval = response["trial_bootstrap_95_interval"]
    gates = {
        "every_trial_contains_events": bool(
            summaries["event_count"]["minimum"] > 0.0
        ),
        "event_response_is_tangential_lag": bool(response_interval[1] < 0.0),
        "mean_response_within_measured_interval": bool(
            REAL_RESPONSE_INTERVAL[0]
            <= response["mean"]
            <= REAL_RESPONSE_INTERVAL[1]
        ),
        "validation_interval_overlaps_measured_interval": bool(
            response_interval[0] <= REAL_RESPONSE_INTERVAL[1]
            and response_interval[1] >= REAL_RESPONSE_INTERVAL[0]
        ),
        "no_gaze_conditioned_force_injection": bool(
            summaries["motor_disturbance_max_n"]["maximum"] == 0.0
        ),
        "no_robot_force_limiting": bool(
            summaries["robot_limit_fraction"]["maximum"] == 0.0
        ),
    }
    report = {
        "scope": "stateful_gaze_event_reaction_delay_independent_validation",
        "training_started": False,
        "screening_report": str(screen_path.relative_to(ROOT)),
        "candidate_delay_seconds": float(selected),
        "recovery_withdrawal_gain_during_validation": 0.0,
        "trials": TRIALS,
        "independent_seed_range": [SEED_START, SEED_START + TRIALS - 1],
        "real_data_target": {
            "mean_event_tangential_change_0_5s_radius_fraction": (
                REAL_RESPONSE_MEAN
            ),
            "trial_bootstrap_95_interval": list(REAL_RESPONSE_INTERVAL),
            "source": "reports/E0_GAZE_STATE_25HZ_CALIBRATION.json",
        },
        "summaries": summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "next_step": (
            "register delay and run combined nine-state mechanism audit"
            if all(gates.values())
            else "stop before policy training and revise motor coupling"
        ),
    }
    output = ROOT / "reports" / "E0_STATEFUL_GAZE_DELAY_VALIDATION.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output, flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
