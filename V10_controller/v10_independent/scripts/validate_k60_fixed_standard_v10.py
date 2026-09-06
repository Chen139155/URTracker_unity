"""Validate the approved K=60 calibration against the fixed task standard."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
import validate_k40_fixed_standard_v10 as shared  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
OUTPUTS = {
    "low": ROOT / "reports" / "E1_K60_LOW_ABILITY_FIXED_STANDARD_VALIDATION.json",
    "middle_high": ROOT / "reports" / "E1_K60_MIDDLE_HIGH_FIXED_STANDARD_VALIDATION.json",
}


def run(cohort: str) -> dict:
    output = OUTPUTS[cohort]
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(CONFIG)
    all_scenarios = {row.scenario_id: row for row in pilot._training_scenarios()}
    rows = [
        shared._run_scenario(config, all_scenarios[index])
        for index in shared.SCENARIO_IDS[cohort]
    ]
    gates = {
        "configuration_revision_is_k60_revision": (
            CONFIGURATION_REVISION == "V10-R20260807-02"
        ),
        "baseline_k_is_60_n_per_m": bool(
            np.isclose(config.base_k_n_per_m, 60.0, rtol=0.0, atol=1e-12)
        ),
        "baseline_damping_ratio_is_one": bool(
            np.isclose(
                config.base_d_n_s_per_m
                / (2.0 * np.sqrt(config.base_k_n_per_m * config.base_m_kg)),
                1.0,
                rtol=0.0,
                atol=1e-12,
            )
        ),
        "maximum_k_is_120_n_per_m": all(
            np.isclose(
                row["maximum_applied_k_n_per_m"],
                120.0,
                rtol=0.0,
                atol=1e-9,
            )
            for row in rows
        ),
        "exact_requested_scenarios": tuple(
            row["scenario_id"] for row in rows
        ) == shared.SCENARIO_IDS[cohort],
        "fixed_upper_action_requested": all(
            row["requested_residual"] == 1.0
            and np.isclose(row["normalized_action"], 1.0)
            for row in rows
        ),
        "complete_25_second_episodes": all(
            row["physical_step_count"] == config.max_steps
            and row["ended_by_time_limit"]
            for row in rows
        ),
        "all_values_finite": all(row["all_finite"] for row in rows),
        "every_mean_tracking_error_at_or_below_20mm": all(
            row["mean_tracking_error_m"] <= shared.TOLERANCE_M + 1e-12
            for row in rows
        ),
        "every_time_above_50mm_is_zero": all(
            row["time_above_50mm_seconds"] <= 1e-12 for row in rows
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": f"K=60 fixed +1.0 {cohort} fixed-standard validation",
        "cohort": cohort,
        "network_updates": 0,
        "qualification_rule": {
            "mean_tracking_error_at_or_below_m": shared.TOLERANCE_M,
            "time_above_recoverable_boundary_seconds": 0.0,
            "recoverable_boundary_m": shared.RECOVERABLE_M,
        },
        "calibration": {
            "base_k_n_per_m": config.base_k_n_per_m,
            "base_d_n_s_per_m": config.base_d_n_s_per_m,
            "base_m_kg": config.base_m_kg,
            "damping_ratio": config.base_d_n_s_per_m
            / (2.0 * np.sqrt(config.base_k_n_per_m * config.base_m_kg)),
            "maximum_k_n_per_m": 2.0 * config.base_k_n_per_m,
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "scenarios": rows,
        "source_hashes": {
            str(path.resolve()): shared._sha256(path)
            for path in (
                CONFIG,
                Path(__file__),
                ROOT / "scripts" / "validate_k40_fixed_standard_v10.py",
                ROOT / "src" / "v10_env" / "config.py",
                ROOT
                / "src"
                / "v10_candidates"
                / "action_conditioned_training.py",
            )
        },
    }
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cohort", choices=tuple(shared.SCENARIO_IDS), required=True
    )
    args = parser.parse_args()
    report = run(args.cohort)
    print(
        json.dumps(
            {
                "cohort": report["cohort"],
                "all_gates_passed": report["all_gates_passed"],
                "scenarios": [
                    {
                        "scenario_id": row["scenario_id"],
                        "mean_tracking_error_mm": 1_000.0
                        * row["mean_tracking_error_m"],
                        "time_above_50mm_seconds": row[
                            "time_above_50mm_seconds"
                        ],
                        "qualified": row["qualified"],
                    }
                    for row in report["scenarios"]
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
