"""Migrate frozen behavior-patient replay to the compact observation contract."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_policy.replay_testbench import ReplayTestbench


SOURCE_ORDER = (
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
TARGET_ORDER = (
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
SOURCE_INDICES = tuple(
    SOURCE_ORDER.index(name)
    for name in TARGET_ORDER
    if name != "current_delta_k_norm"
)
TARGET_PROFILE = "compact_tracking_force_gaze_history_applied_k"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def migrated_observations(
    source: np.ndarray,
    current_action: np.ndarray,
) -> np.ndarray:
    return np.column_stack(
        [source[:, SOURCE_INDICES], current_action[:, 0]]
    ).astype(np.float32)


def migrate_split(source_path: Path, destination_path: Path) -> dict[str, Any]:
    source_manifest_path = source_path.with_suffix(".manifest.json")
    source_manifest = json.loads(
        source_manifest_path.read_text(encoding="utf-8")
    )
    source_hash = sha256(source_path)
    if source_hash != source_manifest["dataset_sha256"]:
        raise ValueError(f"source dataset hash mismatch: {source_path}")
    with np.load(source_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}

    previous_action = np.zeros_like(arrays["actions"], dtype=np.float32)
    same_episode = arrays["episode_ids"][1:] == arrays["episode_ids"][:-1]
    previous_action[1:, 0] = np.where(
        same_episode,
        arrays["actions"][:-1, 0],
        0.0,
    )
    arrays["observations"] = migrated_observations(
        arrays["observations"],
        previous_action,
    )
    arrays["next_observations"] = migrated_observations(
        arrays["next_observations"],
        arrays["actions"],
    )

    if destination_path.exists():
        raise FileExistsError(f"destination already exists: {destination_path}")
    np.savez_compressed(destination_path, **arrays)
    destination_hash = sha256(destination_path)
    destination_manifest_path = destination_path.with_suffix(".manifest.json")
    manifest = dict(source_manifest)
    manifest.update(
        {
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": TARGET_PROFILE,
            "action_contract": ACTION_CONTRACT_VERSION,
            "observation_order": list(TARGET_ORDER),
            "dataset_path": str(destination_path.resolve()),
            "dataset_sha256": destination_hash,
            "migration": {
                "type": "exact_observation_contract_projection",
                "source_dataset_path": str(source_path.resolve()),
                "source_dataset_sha256": source_hash,
                "source_manifest_path": str(source_manifest_path.resolve()),
                "source_manifest_sha256": sha256(source_manifest_path),
                "retained_source_indices": list(SOURCE_INDICES),
                "current_delta_k_rule": (
                    "zero at reset; otherwise previous transition executed normalized action"
                ),
                "next_delta_k_rule": "current transition executed normalized action",
                "dynamics_recomputed": False,
            },
        }
    )
    destination_manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    validation = ReplayTestbench(arrays=arrays, manifest=manifest).validate()
    continuity_error = float(
        np.max(
            np.abs(
                arrays["next_observations"][:-1][same_episode]
                - arrays["observations"][1:][same_episode]
            )
        )
    )
    return {
        "source": str(source_path.resolve()),
        "destination": str(destination_path.resolve()),
        "source_sha256": source_hash,
        "destination_sha256": destination_hash,
        "manifest": str(destination_manifest_path.resolve()),
        "transition_count": int(len(arrays["rewards"])),
        "observation_shape": list(arrays["observations"].shape),
        "continuity_maximum_absolute_error": continuity_error,
        "validation": validation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-source",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_FULL.npz",
    )
    parser.add_argument(
        "--validation-source",
        type=Path,
        default=ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_FULL.npz",
    )
    parser.add_argument(
        "--train-destination",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--validation-destination",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_COMPACT_OBSERVABLE_MIGRATION.json"
        ),
    )
    args = parser.parse_args()
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": TARGET_PROFILE,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "exact frozen-replay observation-contract migration",
        "simulator_steps": 0,
        "learner_training_steps": 0,
        "target_observation_order": list(TARGET_ORDER),
        "train": migrate_split(args.train_source, args.train_destination),
        "validation": migrate_split(
            args.validation_source,
            args.validation_destination,
        ),
        "source_hashes": {
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
            str((ROOT / "configs" / "v10_default.yaml").resolve()): sha256(
                ROOT / "configs" / "v10_default.yaml"
            ),
        },
    }
    report["gates"] = {
        "train_shape_is_14": report["train"]["observation_shape"][1] == 14,
        "validation_shape_is_14": (
            report["validation"]["observation_shape"][1] == 14
        ),
        "train_continuity_exact": (
            report["train"]["continuity_maximum_absolute_error"] == 0.0
        ),
        "validation_continuity_exact": (
            report["validation"]["continuity_maximum_absolute_error"] == 0.0
        ),
        "no_train_numerical_failure": (
            report["train"]["validation"]["numerical_failure_count"] == 0
        ),
        "no_validation_numerical_failure": (
            report["validation"]["validation"]["numerical_failure_count"] == 0
        ),
    }
    report["all_gates_passed"] = all(report["gates"].values())
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "train": report["train"]["observation_shape"],
                "validation": report["validation"]["observation_shape"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
