"""Test reference-phase sufficiency using only frozen second-stage data."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_second_stage_model_classes_v10 import (  # noqa: E402
    GRID,
    OBSERVABILITY,
    TRAIN,
    VALIDATION,
    _affine_action_curves,
    _evaluate,
    _one_nearest_neighbour_curves,
    _state_table,
)
from v10_candidates.second_stage_dataset import (  # noqa: E402
    load_second_stage_response_dataset,
)


OUTPUT = ROOT / "reports" / "E1_SECOND_STAGE_REFERENCE_STATE_DIAGNOSTIC.json"
CHECKPOINT_SECONDS = 3.12
TRAJECTORY_PERIOD_SECONDS = 8.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _with_reference_phase(table: dict) -> dict:
    phase = np.asarray(
        [row["initial_phase_rad"] for row in table["rows"]], dtype=np.float64
    ) + 2.0 * math.pi * CHECKPOINT_SECONDS / TRAJECTORY_PERIOD_SECONDS
    reference = np.column_stack([np.sin(phase), np.cos(phase)])
    return {
        **table,
        "observations": np.column_stack([table["observations"], reference]),
    }


def main() -> None:
    sources = (TRAIN, VALIDATION, OBSERVABILITY)
    hashes_before = {path.name: _sha256(path) for path in sources}
    train = _state_table(load_second_stage_response_dataset(TRAIN))
    validation = _state_table(load_second_stage_response_dataset(VALIDATION))
    train_augmented = _with_reference_phase(train)
    validation_augmented = _with_reference_phase(validation)
    observation_report = json.loads(OBSERVABILITY.read_text(encoding="utf-8"))
    order = observation_report["observation_order"]
    mechanical = np.asarray(
        [order.index(name) for name in observation_report["mechanical_features"]],
        dtype=int,
    )
    full = np.arange(len(order), dtype=int)
    phase_indices = np.asarray([len(order), len(order) + 1], dtype=int)
    views = {
        "current_full": full,
        "full_plus_reference_phase": np.concatenate([full, phase_indices]),
        "mechanical_plus_reference_phase": np.concatenate(
            [mechanical, phase_indices]
        ),
        "reference_phase_only": phase_indices,
    }
    predictors = {
        "one_nearest_neighbour_curve": _one_nearest_neighbour_curves,
        "per_action_affine_least_squares": _affine_action_curves,
    }
    results = {}
    for model_name, predictor in predictors.items():
        results[model_name] = {}
        for view_name, indices in views.items():
            predicted = predictor(
                train_augmented,
                validation_augmented,
                indices,
            )
            results[model_name][view_name] = _evaluate(
                validation_augmented,
                predicted,
            )

    phase_minus_current = {}
    for model_name in predictors:
        current_rows = results[model_name]["current_full"]["pair_rows"]
        phase_rows = results[model_name]["full_plus_reference_phase"]["pair_rows"]
        differences = np.asarray(
            [
                phase["measured_conditional_value"]
                - current["measured_conditional_value"]
                for phase, current in zip(phase_rows, current_rows, strict=True)
            ]
        )
        phase_minus_current[model_name] = {
            "mean_measured_value_difference": float(np.mean(differences)),
            "median_measured_value_difference": float(np.median(differences)),
            "positive_fraction": float(np.mean(differences > 0.0)),
            "negative_fraction": float(np.mean(differences < 0.0)),
        }
    hashes_after = {path.name: _sha256(path) for path in sources}
    augmented_passes = any(
        results[model_name][view]["passes_original_critic_outcome_gates"]
        for model_name in predictors
        for view in (
            "full_plus_reference_phase",
            "mechanical_plus_reference_phase",
        )
    )
    improves_mean_and_median = any(
        value["mean_measured_value_difference"] > 0.0
        and value["median_measured_value_difference"] > 0.0
        for value in phase_minus_current.values()
    )
    report = {
        "scope": "second_stage_frozen_reference_state_sufficiency_diagnostic",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": "docs/V10_SECOND_STAGE_REFERENCE_STATE_DIAGNOSTIC.md",
        "simulator_called": False,
        "controller_observation_changed": False,
        "critic_retrained": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "checkpoint_seconds": CHECKPOINT_SECONDS,
        "trajectory_period_seconds": TRAJECTORY_PERIOD_SECONDS,
        "diagnostic_reference_features": ["sin_target_phase", "cos_target_phase"],
        "source_hashes": hashes_before,
        "results": results,
        "phase_augmented_minus_current_full": phase_minus_current,
        "sources_unchanged": hashes_before == hashes_after,
        "any_phase_augmented_view_passes_original_gates": augmented_passes,
        "phase_improves_mean_and_median_measured_value": improves_mean_and_median,
        "decision": (
            "reference direction is the primary missing observation candidate"
            if augmented_passes
            else "reference phase alone is insufficient"
            if not improves_mean_and_median
            else "reference phase helps but does not satisfy the action-selection gates"
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        model_name: {
            view_name: {
                key: value
                for key, value in summary.items()
                if key not in {"pair_rows", "by_ability"}
            }
            for view_name, summary in model_results.items()
        }
        for model_name, model_results in results.items()
    }
    print(OUTPUT)
    print(
        json.dumps(
            {
                "results": compact,
                "phase_augmented_minus_current_full": phase_minus_current,
                "sources_unchanged": report["sources_unchanged"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
