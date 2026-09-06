"""Audit a deployable compact observation against the frozen V10 replay."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CURRENT_ORDER = (
    "e_m_norm",
    "e_c_norm",
    "e_norm",
    "rho",
    "d_e_norm",
    "is_active",
    "f_motion_norm",
    "f_correction_norm",
    "e_bar_norm",
    "patient_task_support_norm",
    "response_e_mean_norm",
    "response_e_std_norm",
    "response_patient_support_mean_norm",
    "response_patient_support_std_norm",
    "response_f_motion_mean_norm",
    "response_f_motion_std_norm",
    "response_f_correction_mean_norm",
    "response_f_correction_std_norm",
    "response_gaze_mean_norm",
    "response_gaze_std_norm",
)
COMPACT_ORDER = (
    "e_c_norm",
    "e_norm",
    "d_e_norm",
    "f_motion_norm",
    "f_correction_norm",
    "response_e_mean_norm",
    "response_e_std_norm",
    "response_f_motion_mean_norm",
    "response_f_motion_std_norm",
    "response_f_correction_mean_norm",
    "response_f_correction_std_norm",
    "response_gaze_mean_norm",
    "response_gaze_std_norm",
    "current_delta_k_norm",
)
REMOVALS = {
    "rho": "episode progress, not a patient or sensor measurement",
    "is_active": "constant one in the current continuous task",
    "e_m_norm": "one-second error mean duplicated by current and four-second response error",
    "e_bar_norm": "0.25-second error mean correlated with current error",
    "patient_task_support_norm": "derived from current error and directional force components",
    "response_patient_support_mean_norm": "derived response summary overlapping directional force histories",
    "response_patient_support_std_norm": "derived response summary overlapping directional force histories",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict[str, np.ndarray]:
    names = (
        "observations",
        "actions",
        "abilities",
        "participation_low",
        "gaze_grade_codes",
        "episode_ids",
    )
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in names}


def previous_executed_action(data: dict[str, np.ndarray]) -> np.ndarray:
    previous = np.zeros_like(data["actions"], dtype=np.float32)
    same_episode = data["episode_ids"][1:] == data["episode_ids"][:-1]
    previous[1:, 0] = np.where(
        same_episode,
        data["actions"][:-1, 0],
        0.0,
    )
    return previous


def view(
    data: dict[str, np.ndarray],
    fields: tuple[str, ...],
) -> np.ndarray:
    columns = []
    previous = previous_executed_action(data)
    for field in fields:
        if field == "current_delta_k_norm":
            columns.append(previous[:, 0])
        else:
            columns.append(data["observations"][:, CURRENT_ORDER.index(field)])
    return np.column_stack(columns).astype(np.float64)


def balanced_nearest_centroid(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
) -> dict[str, Any]:
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    standardized_train = (train_x - mean) / scale
    standardized_validation = (validation_x - mean) / scale
    classes = np.unique(train_y)
    centroids = np.vstack(
        [standardized_train[train_y == label].mean(axis=0) for label in classes]
    )
    distances = np.sum(
        (
            standardized_validation[:, None, :]
            - centroids[None, :, :]
        )
        ** 2,
        axis=2,
    )
    predictions = classes[np.argmin(distances, axis=1)]
    recalls = {
        str(int(label)): float(
            np.mean(predictions[validation_y == label] == label)
        )
        for label in classes
    }
    return {
        "balanced_accuracy": float(np.mean(list(recalls.values()))),
        "class_recalls": recalls,
    }


def strongest_correlations(observations: np.ndarray) -> list[dict[str, Any]]:
    deployable_indices = [
        index
        for index, name in enumerate(CURRENT_ORDER)
        if name not in ("rho", "is_active")
    ]
    values = observations[:, deployable_indices].astype(np.float64)
    correlation = np.corrcoef(values, rowvar=False)
    rows = []
    for left in range(len(deployable_indices)):
        for right in range(left):
            rows.append(
                {
                    "absolute_correlation": float(abs(correlation[left, right])),
                    "correlation": float(correlation[left, right]),
                    "left": CURRENT_ORDER[deployable_indices[left]],
                    "right": CURRENT_ORDER[deployable_indices[right]],
                }
            )
    return sorted(
        rows,
        key=lambda row: row["absolute_correlation"],
        reverse=True,
    )[:20]


def audit(train_path: Path, validation_path: Path) -> dict[str, Any]:
    train = load(train_path)
    validation = load(validation_path)
    views = {
        "current20": CURRENT_ORDER,
        "deployable18": tuple(
            field for field in CURRENT_ORDER if field not in ("rho", "is_active")
        ),
        "compact14": COMPACT_ORDER,
    }
    labels = {
        "ability": (
            np.rint(train["abilities"] * 10).astype(np.int8),
            np.rint(validation["abilities"] * 10).astype(np.int8),
        ),
        "participation": (
            train["participation_low"].astype(np.int8),
            validation["participation_low"].astype(np.int8),
        ),
        "gaze_grade": (
            train["gaze_grade_codes"].astype(np.int8),
            validation["gaze_grade_codes"].astype(np.int8),
        ),
        "gaze_abnormal": (
            (train["gaze_grade_codes"] > 0).astype(np.int8),
            (validation["gaze_grade_codes"] > 0).astype(np.int8),
        ),
    }
    results: dict[str, Any] = {}
    for view_name, fields in views.items():
        train_x = view(train, fields)
        validation_x = view(validation, fields)
        results[view_name] = {
            "dimension": len(fields),
            "order": list(fields),
            "validation_diagnostics": {
                label_name: balanced_nearest_centroid(
                    train_x,
                    train_y,
                    validation_x,
                    validation_y,
                )
                for label_name, (train_y, validation_y) in labels.items()
            },
        }

    baseline = results["current20"]["validation_diagnostics"]
    compact = results["compact14"]["validation_diagnostics"]
    differences = {
        label: float(
            compact[label]["balanced_accuracy"]
            - baseline[label]["balanced_accuracy"]
        )
        for label in labels
    }
    return {
        "project": "V10",
        "source_configuration_revision": "V10-R20260804-01",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "frozen-replay deployable observation redundancy audit",
        "learner_training_steps": 0,
        "simulator_steps": 0,
        "method": (
            "Training-split standardized nearest centroids evaluated on the "
            "untouched validation replay; hidden labels are used only as audit targets."
        ),
        "candidate_order": list(COMPACT_ORDER),
        "removed_fields": REMOVALS,
        "all_candidate_fields_deployable": True,
        "hidden_patient_fields_in_candidate": [],
        "views": results,
        "compact_minus_current_balanced_accuracy": differences,
        "all_diagnostic_balanced_accuracies_non_decreasing": all(
            difference >= 0.0 for difference in differences.values()
        ),
        "strongest_current_feature_correlations": strongest_correlations(
            train["observations"]
        ),
        "source_hashes": {
            str(train_path.resolve()): sha256(train_path),
            str(validation_path.resolve()): sha256(validation_path),
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_FULL.npz",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_FULL.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "E1_COMPACT_OBSERVATION_AUDIT.json",
    )
    args = parser.parse_args()
    report = audit(args.train, args.validation)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "candidate_dimension": len(COMPACT_ORDER),
                "balanced_accuracy_differences": report[
                    "compact_minus_current_balanced_accuracy"
                ],
                "non_decreasing": report[
                    "all_diagnostic_balanced_accuracies_non_decreasing"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
