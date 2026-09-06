"""Validate the screened binary gaze-event delay on independent seeds."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scan_binary_gaze_event_delay_v10 import (  # noqa: E402
    bootstrap_mean_interval,
    paired_metrics,
    run_trial,
)
from v10_env.config import V10EnvConfig  # noqa: E402


TRIALS = 32
EPISODE_SECONDS = 25.0
REAL_RESPONSE_MEAN = -0.039212
REAL_RESPONSE_INTERVAL = (-0.054318, -0.023604)


def summarize(values: np.ndarray, *, seed: int) -> dict[str, object]:
    return {
        "mean": float(np.mean(values)),
        "trial_bootstrap_95_interval": bootstrap_mean_interval(
            values,
            seed=seed,
        ),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "trials": int(len(values)),
    }


def main() -> None:
    screen_path = ROOT / "reports" / "E0_BINARY_GAZE_EVENT_DELAY_SCREEN.json"
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    selected = screen["selected_candidate_delay_seconds"]
    if selected is None:
        raise RuntimeError("The screening report contains no eligible candidate")

    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    candidate = replace(
        base,
        episode_seconds=EPISODE_SECONDS,
        visual_motor=replace(
            base.visual_motor,
            enabled=True,
            mode="binary_event_delay_v1",
            event_effect_duration_seconds=0.50,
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
        seed = 20264001 + trial
        print(f"[{trial + 1:02d}/{TRIALS:02d}] paired seed {seed}", flush=True)
        rows.append(
            paired_metrics(
                run_trial(candidate, seed=seed),
                run_trial(control, seed=seed),
            )
        )

    summaries = {
        name: summarize(
            np.asarray([row[name] for row in rows], dtype=np.float64),
            seed=20265001 + index,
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
        "mean_response_within_real_data_interval": bool(
            REAL_RESPONSE_INTERVAL[0]
            <= response["mean"]
            <= REAL_RESPONSE_INTERVAL[1]
        ),
        "no_gaze_conditioned_force_injection": bool(
            summaries["motor_disturbance_max_n"]["maximum"] == 0.0
        ),
        "no_robot_force_limiting": bool(
            summaries["robot_limit_fraction"]["maximum"] == 0.0
        ),
    }
    report = {
        "scope": "binary_gaze_event_fixed_delay_independent_validation",
        "training_started": False,
        "screening_report": str(screen_path.relative_to(ROOT)),
        "candidate_delay_seconds": float(selected),
        "effect_duration_seconds": 0.50,
        "trials": TRIALS,
        "independent_seed_range": [20264001, 20264001 + TRIALS - 1],
        "real_data_target": {
            "mean_event_tangential_change_0_5s_radius_fraction": (
                REAL_RESPONSE_MEAN
            ),
            "trial_bootstrap_95_interval": list(REAL_RESPONSE_INTERVAL),
            "source": "reports/E0_GAZE_EVENT_MOTOR_RESPONSE_AUDIT.json",
        },
        "summaries": summaries,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "next_step": (
            "write_candidate_to_default_and_run_nine_state_audit"
            if all(gates.values())
            else "stop_before_policy_training_and_revise_mechanism"
        ),
    }
    output = ROOT / "reports" / "E0_BINARY_GAZE_EVENT_DELAY_VALIDATION.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output, flush=True)


if __name__ == "__main__":
    main()
