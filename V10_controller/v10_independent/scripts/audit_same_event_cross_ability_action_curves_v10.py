"""Audit same-event action ordering across ability and task direction."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit_same_event_early_late_action_curves_v10 import (  # noqa: E402
    ACTION_GRID,
    DECISION_SECONDS,
    FOLLOWUP_SECONDS,
    SCENARIO_SEED,
    _audit_checkpoint,
    _sha256,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402


ABILITIES = (0.20, 0.50, 0.80)
PHASES = {
    "phase_0": 0.0,
    "phase_pi_over_2": float(np.pi / 2.0),
}


def _case_key(phase_name: str, ability: float) -> str:
    return f"{phase_name}__ability_{ability:.2f}"


def _best(case: dict[str, Any], checkpoint: str) -> float:
    return float(case[checkpoint]["best_residual"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E0_SAME_EVENT_CROSS_ABILITY_ACTION_CURVES.json"
        ),
    )
    args = parser.parse_args()
    config = V10EnvConfig.from_yaml(args.config)

    cases: dict[str, dict[str, Any]] = {}
    for phase_name, phase_rad in PHASES.items():
        for ability in ABILITIES:
            key = _case_key(phase_name, ability)
            cases[key] = {
                "phase_name": phase_name,
                "initial_phase_rad": phase_rad,
                "ability": ability,
                "early": _audit_checkpoint(
                    config,
                    "event_onset",
                    ability=ability,
                    initial_phase_rad=phase_rad,
                ),
                "persistent": _audit_checkpoint(
                    config,
                    "persistent_4s",
                    ability=ability,
                    initial_phase_rad=phase_rad,
                ),
            }

    gates: dict[str, bool] = {}
    for key, case in cases.items():
        for checkpoint in ("early", "persistent"):
            for gate_name, passed in case[checkpoint]["gates"].items():
                gates[f"{key}.{checkpoint}.{gate_name}"] = bool(passed)

    for checkpoint in ("early", "persistent"):
        provenance = {
            (
                case[checkpoint]["shared_prefix"]["time_seconds"],
                case[checkpoint]["shared_prefix"]["gaze_source_sequence_index"],
                case[checkpoint]["shared_prefix"]["gaze_source_start_index"],
                case[checkpoint]["shared_prefix"]["gaze_event_elapsed_seconds"],
            )
            for case in cases.values()
        }
        recruitment = np.asarray(
            [
                case[checkpoint]["shared_prefix"]["recruitment_fraction"]
                for case in cases.values()
            ],
            dtype=np.float64,
        )
        gates[f"{checkpoint}.matched_gaze_provenance"] = len(provenance) == 1
        gates[f"{checkpoint}.matched_recruitment"] = bool(
            np.ptp(recruitment) <= 1.0e-12
        )

    summaries: dict[str, Any] = {}
    for phase_name in PHASES:
        phase_cases = {
            ability: cases[_case_key(phase_name, ability)]
            for ability in ABILITIES
        }
        summaries[phase_name] = {
            "best_residual_by_ability": {
                checkpoint: {
                    f"{ability:.2f}": _best(phase_cases[ability], checkpoint)
                    for ability in ABILITIES
                }
                for checkpoint in ("early", "persistent")
            },
            "persistent_minus_early_best_residual": {
                f"{ability:.2f}": (
                    _best(phase_cases[ability], "persistent")
                    - _best(phase_cases[ability], "early")
                )
                for ability in ABILITIES
            },
        }
        for checkpoint in ("early", "persistent"):
            best_actions = [
                _best(phase_cases[ability], checkpoint)
                for ability in ABILITIES
            ]
            gates[f"{phase_name}.{checkpoint}.ability_order_is_monotone"] = (
                best_actions[0] >= best_actions[1] >= best_actions[2]
            )
            gates[f"{phase_name}.{checkpoint}.low_exceeds_high_ability"] = (
                best_actions[0] > best_actions[2]
            )
        gates[f"{phase_name}.low_ability_does_not_reduce_after_persistence"] = (
            _best(phase_cases[0.20], "persistent")
            >= _best(phase_cases[0.20], "early")
        )
        for ability in (0.50, 0.80):
            gates[
                f"{phase_name}.ability_{ability:.2f}_increases_after_persistence"
            ] = (
                _best(phase_cases[ability], "persistent")
                > _best(phase_cases[ability], "early")
            )

    source_paths = (
        args.config,
        ROOT / "src" / "v10_env" / "behavior.py",
        ROOT / "src" / "v10_env" / "gaze_generator.py",
        ROOT / "src" / "v10_env" / "patient.py",
        ROOT / "src" / "v10_env" / "env.py",
        ROOT / "src" / "v10_env" / "reward.py",
        ROOT / "scripts" / "audit_same_event_early_late_action_curves_v10.py",
        Path(__file__),
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "same measured gaze event across ability and task direction",
        "learner_training_steps": 0,
        "optimizer_steps": 0,
        "scenario_seed": SCENARIO_SEED,
        "abilities": list(ABILITIES),
        "phases": PHASES,
        "action_grid": list(ACTION_GRID),
        "candidate_action_seconds": DECISION_SECONDS,
        "common_followup_seconds": FOLLOWUP_SECONDS,
        "summaries": summaries,
        "cases": cases,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in source_paths
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "summaries": summaries,
                "failed_gates": [
                    name for name, passed in gates.items() if not passed
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
