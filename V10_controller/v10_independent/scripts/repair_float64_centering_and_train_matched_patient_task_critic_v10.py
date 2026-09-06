"""Repair centered-return serialization and run the approved Critic fit.

This continuation never calls the simulator. It derives immutable datasets from
the recorded matched-branch artifacts, changing only ``centered_returns`` to an
exact float64 re-centering of the stored empirical returns.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.patient_context_sequence import ACTION_RUN_BLOCKS
from v10_candidates.patient_task_critic import (
    SequentialTwinTaskCritic,
    action_selection_summary,
    center_action_returns,
    trainable_parameter_count,
)
from v10_env.config import V10EnvConfig


CONFIG_PATH = ROOT / "configs" / "v10_default.yaml"
MODEL_SOURCE_PATH = ROOT / "src" / "v10_candidates" / "patient_task_critic.py"
ORIGINAL_SCRIPT_PATH = ROOT / "scripts" / "train_matched_patient_task_critic_v10.py"
ORIGINAL_AUDIT_PATH = ROOT / "reports" / "E1_MATCHED_PATIENT_TASK_BRANCH_DATA_AUDIT.json"
REPAIR_AUDIT_PATH = (
    ROOT / "reports" / "E1_MATCHED_PATIENT_TASK_FLOAT64_CENTERING_REPAIR_AUDIT.json"
)
CRITIC_REPORT_PATH = (
    ROOT / "reports" / "E1_MATCHED_PATIENT_TASK_FLOAT64_CENTERED_TWIN_CRITIC_SEED5701.json"
)
CRITIC_MODEL_PATH = CRITIC_REPORT_PATH.with_suffix(".critic_model.pt")

SPLITS = ("train", "validation", "test")
SOURCE_DATASET_PATHS = {
    split: ROOT
    / "reports"
    / f"E1_MATCHED_PATIENT_TASK_BRANCH_{split.upper()}_DATASET.npz"
    for split in SPLITS
}
DERIVED_DATASET_PATHS = {
    split: ROOT
    / "reports"
    / f"E1_MATCHED_PATIENT_TASK_BRANCH_{split.upper()}_FLOAT64_CENTERED_DATASET.npz"
    for split in SPLITS
}

MODEL_SEED = 5701
TRAINING_UPDATES = 600
STATE_BATCH_SIZE = 32
LEARNING_RATE = 1.0e-3
CENTERING_TOLERANCE = 1.0e-5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.array(archive[name], copy=True) for name in archive.files}


def _maximum_initial_observation_error(arrays: dict[str, np.ndarray]) -> float:
    initial = arrays["branch_observations"][:, :, 0, :].astype(np.float64)
    return float(np.max(np.abs(initial - initial[:, :1, :])))


def _maximum_candidate_action_error(arrays: dict[str, np.ndarray]) -> float:
    candidate = arrays["branch_actions"][:, :, :ACTION_RUN_BLOCKS, :].astype(np.float64)
    expected = arrays["normalized_action_grid"].astype(np.float64)[None, :, None, :]
    return float(np.max(np.abs(candidate - expected)))


def _maximum_continuation_error(arrays: dict[str, np.ndarray]) -> float:
    continuation = arrays["branch_actions"][:, :, ACTION_RUN_BLOCKS:, :].astype(np.float64)
    return float(np.max(np.abs(continuation - continuation[:, :1, :, :])))


def _derive_split(
    split: str,
    original_audit: dict[str, Any],
    base: V10EnvConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    source_path = SOURCE_DATASET_PATHS[split]
    source_manifest_path = source_path.with_suffix(".manifest.json")
    source_manifest = _read_json(source_manifest_path)
    source_arrays = _load_npz(source_path)
    derived_arrays = {
        name: np.array(value, copy=True) for name, value in source_arrays.items()
    }
    derived_arrays["centered_returns"] = center_action_returns(
        source_arrays["empirical_returns"].astype(np.float64)
    )

    source_artifact = original_audit["artifacts"][split]
    source_split_audit = original_audit["splits"][split]
    source_non_centering_gates = {
        name: bool(value)
        for name, value in source_split_audit["gates"].items()
        if name != "centered_return_rows_sum_to_zero"
    }
    unchanged_fields = [name for name in source_arrays if name != "centered_returns"]
    state_count = int(source_split_audit["state_count"])
    branch_blocks = int(source_split_audit["branch_blocks_after_checkpoint"])
    centered_sum_error = float(
        np.max(np.abs(np.sum(derived_arrays["centered_returns"], axis=1)))
    )
    original_centered_sum_error = float(
        np.max(
            np.abs(
                np.sum(source_arrays["centered_returns"].astype(np.float64), axis=1)
            )
        )
    )
    initial_error = _maximum_initial_observation_error(derived_arrays)
    candidate_error = _maximum_candidate_action_error(derived_arrays)
    continuation_error = _maximum_continuation_error(derived_arrays)
    oracle = action_selection_summary(
        derived_arrays["empirical_returns"],
        derived_arrays["empirical_returns"],
        derived_arrays["residual_action_grid"],
        derived_arrays["phenotype_names"],
    ).summary
    compatibility = {
        "project": source_manifest.get("project") == "V10",
        "configuration_revision": source_manifest.get("configuration_revision")
        == CONFIGURATION_REVISION,
        "observation_contract": source_manifest.get("observation_contract")
        == OBSERVATION_CONTRACT_VERSION,
        "observation_profile": source_manifest.get("observation_profile")
        == base.observation_profile,
        "action_contract": source_manifest.get("action_contract")
        == ACTION_CONTRACT_VERSION,
        "action_profile": source_manifest.get("action_profile") == base.action_profile,
    }
    gates = {
        "source_dataset_hash_matches_failed_audit": _sha256(source_path)
        == source_artifact["dataset_sha256"],
        "source_manifest_hash_matches_failed_audit": _sha256(source_manifest_path)
        == source_artifact["manifest_sha256"],
        "source_manifest_dataset_hash_matches": source_manifest.get("dataset_sha256")
        == _sha256(source_path),
        "source_compatibility_identifiers_match_current": all(compatibility.values()),
        "source_non_centering_gates_passed": all(source_non_centering_gates.values()),
        "same_field_set": set(derived_arrays) == set(source_arrays),
        "all_non_centered_fields_bitwise_equal": all(
            np.array_equal(derived_arrays[name], source_arrays[name])
            for name in unchanged_fields
        ),
        "centered_returns_are_float64": derived_arrays["centered_returns"].dtype
        == np.dtype(np.float64),
        "centered_returns_equal_float64_recalculation": np.array_equal(
            derived_arrays["centered_returns"],
            center_action_returns(source_arrays["empirical_returns"].astype(np.float64)),
        ),
        "centered_return_rows_sum_to_zero": centered_sum_error
        <= CENTERING_TOLERANCE,
        "expected_state_and_action_shape": derived_arrays["empirical_returns"].shape
        == (state_count, 7),
        "complete_branch_block_shape": derived_arrays["branch_actions"].shape
        == (state_count, 7, branch_blocks, 1),
        "all_numeric_arrays_finite": all(
            np.all(np.isfinite(values))
            for values in derived_arrays.values()
            if values.dtype.kind in "fiu"
        ),
        "paired_initial_observations_exact": initial_error == 0.0,
        "candidate_action_grid_exact": candidate_error <= 1.0e-7,
        "continuation_schedule_identical_across_actions": continuation_error <= 1.0e-7,
        "no_terminated_branches": not bool(np.any(derived_arrays["branch_terminated"])),
        "every_branch_reaches_time_limit": bool(
            np.all(derived_arrays["branch_truncated"][:, :, -1])
        ),
        "individualized_action_value_present": oracle["oracle_mean_gain_over_shared"]
        > 0.0,
        "more_than_one_empirical_optimal_action": oracle["oracle_unique_action_count"]
        > 1,
    }
    split_audit = {
        "split": split,
        "source_dataset": str(source_path.resolve()),
        "source_dataset_sha256": _sha256(source_path),
        "source_manifest": str(source_manifest_path.resolve()),
        "source_manifest_sha256": _sha256(source_manifest_path),
        "source_centered_returns_dtype": str(source_arrays["centered_returns"].dtype),
        "derived_centered_returns_dtype": str(derived_arrays["centered_returns"].dtype),
        "source_maximum_centered_row_sum_error": original_centered_sum_error,
        "derived_maximum_centered_row_sum_error": centered_sum_error,
        "maximum_paired_initial_observation_error": initial_error,
        "maximum_candidate_action_error": candidate_error,
        "maximum_continuation_mismatch": continuation_error,
        "unchanged_fields": unchanged_fields,
        "compatibility_checks": compatibility,
        "source_non_centering_gates": source_non_centering_gates,
        "oracle": oracle,
        "gates": gates,
        "passed": all(gates.values()),
    }
    return derived_arrays, split_audit


def _save_derived_dataset(
    split: str,
    arrays: dict[str, np.ndarray],
    split_audit: dict[str, Any],
    base: V10EnvConfig,
) -> dict[str, str]:
    path = DERIVED_DATASET_PATHS[split]
    np.savez_compressed(path, **arrays)
    serialized = _load_npz(path)
    if set(serialized) != set(arrays) or not all(
        np.array_equal(serialized[name], arrays[name]) for name in arrays
    ):
        raise RuntimeError(f"serialized derived dataset differs from memory: {path}")
    manifest_path = path.with_suffix(".manifest.json")
    manifest = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "profile": "matched_same_history_full_continuation_float64_centered",
        "split": split,
        "dataset_path": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "derivation": {
            "source_dataset": split_audit["source_dataset"],
            "source_dataset_sha256": split_audit["source_dataset_sha256"],
            "source_manifest": split_audit["source_manifest"],
            "source_manifest_sha256": split_audit["source_manifest_sha256"],
            "changed_field": "centered_returns",
            "changed_field_dtype": "float64",
            "unchanged_fields": split_audit["unchanged_fields"],
            "centering_tolerance": CENTERING_TOLERANCE,
        },
        "audit": split_audit,
        "source_hashes": {
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
            str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
            str(ORIGINAL_SCRIPT_PATH.resolve()): _sha256(ORIGINAL_SCRIPT_PATH),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return {
        "dataset": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
    }


def _standardize_histories(
    datasets: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    train_history = datasets["train"]["histories"].astype(np.float64)
    feature_mean = np.mean(train_history.reshape(-1, train_history.shape[-1]), axis=0)
    feature_std = np.std(train_history.reshape(-1, train_history.shape[-1]), axis=0)
    feature_std = np.where(feature_std > 1.0e-6, feature_std, 1.0)
    standardized = {
        split: ((arrays["histories"].astype(np.float64) - feature_mean) / feature_std).astype(
            np.float32
        )
        for split, arrays in datasets.items()
    }
    return standardized, feature_mean.astype(np.float32), feature_std.astype(np.float32)


def _predict_values(
    model: SequentialTwinTaskCritic,
    histories: np.ndarray,
    action_grid: np.ndarray,
    target_rms: float,
) -> np.ndarray:
    state_count = len(histories)
    repeated_history = np.repeat(histories, len(action_grid), axis=0)
    tiled_actions = np.tile(action_grid, (state_count, 1))
    model.eval()
    with torch.no_grad():
        first, second = model(
            torch.as_tensor(repeated_history, dtype=torch.float32),
            torch.as_tensor(tiled_actions, dtype=torch.float32),
        )
    values = torch.minimum(first, second).cpu().numpy().reshape(state_count, 7)
    values -= np.mean(values, axis=1, keepdims=True)
    return values.astype(np.float64) * target_rms


def _critic_metrics(
    arrays: dict[str, np.ndarray], predicted: np.ndarray, target_rms: float
) -> dict[str, Any]:
    centered = arrays["centered_returns"].astype(np.float64)
    standardized_mse = float(np.mean(((predicted - centered) / target_rms) ** 2))
    permuted = np.roll(predicted, shift=1, axis=1)
    permuted_mse = float(np.mean(((permuted - centered) / target_rms) ** 2))
    selection = action_selection_summary(
        arrays["empirical_returns"],
        predicted,
        arrays["residual_action_grid"],
        arrays["phenotype_names"],
    ).summary
    return {
        "standardized_centered_mse": standardized_mse,
        "one_step_action_permutation_mse": permuted_mse,
        "action_permutation_mse_increase": permuted_mse - standardized_mse,
        "selection": selection,
    }


def _held_out_gates(metrics: dict[str, Any]) -> dict[str, bool]:
    selection = metrics["selection"]
    return {
        "mean_gain_over_best_shared_positive": selection[
            "mean_gain_over_best_shared"
        ]
        > 0.0,
        "median_gain_over_best_shared_nonnegative": selection[
            "median_gain_over_best_shared"
        ]
        >= 0.0,
        "mean_within_state_spearman_positive": selection[
            "mean_within_state_spearman"
        ]
        > 0.0,
        "action_permutation_increases_mse": metrics[
            "action_permutation_mse_increase"
        ]
        > 0.0,
        "all_selected_boundaries_have_empirical_support": selection[
            "unsupported_boundary_fraction"
        ]
        == 0.0,
        "all_phenotype_mean_gains_nonnegative": all(
            row["mean_gain_over_best_shared"] >= 0.0
            for row in selection["by_phenotype"].values()
        ),
    }


def _train_critic(
    datasets: dict[str, dict[str, np.ndarray]],
    artifacts: dict[str, dict[str, str]],
    base: V10EnvConfig,
) -> dict[str, Any]:
    standardized, feature_mean, feature_std = _standardize_histories(datasets)
    centered = datasets["train"]["centered_returns"].astype(np.float64)
    target_rms = float(np.sqrt(np.mean(centered**2)))
    if target_rms <= 1.0e-8:
        raise ValueError("centered return target has zero RMS")

    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = SequentialTwinTaskCritic(standardized["train"].shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(MODEL_SEED)
    action_grid = datasets["train"]["normalized_action_grid"].astype(np.float32)

    initial_prediction = _predict_values(
        model, standardized["train"], action_grid, target_rms
    )
    initial_loss = float(np.mean(((initial_prediction - centered) / target_rms) ** 2))
    losses: list[float] = []
    maximum_gradient_norm = 0.0
    outputs_finite = True
    gradients_finite = True
    for _ in range(TRAINING_UPDATES):
        indices = rng.integers(0, len(centered), size=STATE_BATCH_SIZE)
        histories = np.repeat(standardized["train"][indices], 7, axis=0)
        actions = np.tile(action_grid, (STATE_BATCH_SIZE, 1))
        targets = centered[indices] / target_rms
        first, second = model(
            torch.as_tensor(histories, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.float32),
        )
        first = first.reshape(STATE_BATCH_SIZE, 7)
        second = second.reshape(STATE_BATCH_SIZE, 7)
        first_centered = first - torch.mean(first, dim=1, keepdim=True)
        second_centered = second - torch.mean(second, dim=1, keepdim=True)
        target_tensor = torch.as_tensor(targets, dtype=torch.float32)
        loss = 0.5 * (
            F.mse_loss(first_centered, target_tensor)
            + F.mse_loss(second_centered, target_tensor)
        )
        outputs_finite = outputs_finite and bool(torch.isfinite(loss))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        maximum_gradient_norm = max(maximum_gradient_norm, gradient_norm)
        gradients_finite = gradients_finite and np.isfinite(gradient_norm) and all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )
        if not outputs_finite or not gradients_finite:
            break
        optimizer.step()
        losses.append(float(loss.detach()))

    train_prediction = _predict_values(
        model, standardized["train"], action_grid, target_rms
    )
    final_train_loss = float(np.mean(((train_prediction - centered) / target_rms) ** 2))
    training_gates = {
        "all_requested_updates_completed": len(losses) == TRAINING_UPDATES,
        "training_loss_decreased": final_train_loss < initial_loss,
        "critic_outputs_finite": outputs_finite,
        "critic_gradients_finite": gradients_finite,
    }
    validation_metrics = _critic_metrics(
        datasets["validation"],
        _predict_values(model, standardized["validation"], action_grid, target_rms),
        target_rms,
    )
    validation_gates = _held_out_gates(validation_metrics)
    validation_passed = all(training_gates.values()) and all(validation_gates.values())

    test_metrics: dict[str, Any] | None = None
    test_gates: dict[str, bool] | None = None
    if validation_passed:
        test_metrics = _critic_metrics(
            datasets["test"],
            _predict_values(model, standardized["test"], action_grid, target_rms),
            target_rms,
        )
        test_gates = _held_out_gates(test_metrics)

    all_gates_passed = (
        validation_passed
        and test_gates is not None
        and all(test_gates.values())
    )
    checkpoint = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "seed": MODEL_SEED,
        "updates": len(losses),
        "model_state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "target_rms": target_rms,
        "residual_action_grid": datasets["train"]["residual_action_grid"],
        "normalized_action_grid": action_grid,
        "dataset_artifacts": artifacts,
        "validated": all_gates_passed,
    }
    torch.save(checkpoint, CRITIC_MODEL_PATH)
    report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "matched_same_history_float64_centered_full_continuation_sequential_twin_critic",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "seed": MODEL_SEED,
        "training": {
            "updates_requested": TRAINING_UPDATES,
            "updates_completed": len(losses),
            "state_group_batch_size": STATE_BATCH_SIZE,
            "actions_per_state": 7,
            "learning_rate": LEARNING_RATE,
            "trainable_parameters": trainable_parameter_count(model),
            "target": "same_state_centered_full_continuation_return",
            "target_storage_dtype": "float64",
            "target_rms": target_rms,
            "initial_full_training_mse": initial_loss,
            "final_full_training_mse": final_train_loss,
            "minimum_minibatch_loss": min(losses) if losses else None,
            "maximum_preclip_gradient_norm": maximum_gradient_norm,
        },
        "optimizer_steps": {"critic": len(losses), "actor": 0, "sac": 0},
        "training_gates": training_gates,
        "validation": validation_metrics,
        "validation_gates": validation_gates,
        "validation_passed": validation_passed,
        "test_evaluated": test_metrics is not None,
        "test": test_metrics,
        "test_gates": test_gates,
        "critic_model": str(CRITIC_MODEL_PATH.resolve()),
        "critic_model_sha256": _sha256(CRITIC_MODEL_PATH),
        "dataset_artifacts": artifacts,
        "repair_audit": str(REPAIR_AUDIT_PATH.resolve()),
        "repair_audit_sha256": _sha256(REPAIR_AUDIT_PATH),
        "all_gates_passed": all_gates_passed,
        "decision": (
            "Critic validated; remain stopped before Actor or SAC"
            if all_gates_passed
            else "stop before Actor or SAC"
        ),
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
            str(ORIGINAL_SCRIPT_PATH.resolve()): _sha256(ORIGINAL_SCRIPT_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    CRITIC_REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def _ensure_artifact_preconditions() -> None:
    required = [ORIGINAL_AUDIT_PATH, MODEL_SOURCE_PATH, ORIGINAL_SCRIPT_PATH]
    for split in SPLITS:
        required.extend(
            [
                SOURCE_DATASET_PATHS[split],
                SOURCE_DATASET_PATHS[split].with_suffix(".manifest.json"),
            ]
        )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    outputs = [REPAIR_AUDIT_PATH, CRITIC_REPORT_PATH, CRITIC_MODEL_PATH]
    for path in DERIVED_DATASET_PATHS.values():
        outputs.extend([path, path.with_suffix(".manifest.json")])
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"continuation artifact already exists: {path}")


def main() -> None:
    _ensure_artifact_preconditions()
    base = V10EnvConfig.from_yaml(CONFIG_PATH)
    original_audit = _read_json(ORIGINAL_AUDIT_PATH)
    datasets: dict[str, dict[str, np.ndarray]] = {}
    split_audits: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        arrays, split_audit = _derive_split(split, original_audit, base)
        datasets[split] = arrays
        split_audits[split] = split_audit

    all_data_gates_passed = all(row["passed"] for row in split_audits.values())
    if not all_data_gates_passed:
        raise RuntimeError("derived data gates failed before artifact serialization")

    artifacts = {
        split: _save_derived_dataset(split, datasets[split], split_audits[split], base)
        for split in SPLITS
    }
    repair_audit = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "float64_centering_serialization_repair_without_simulator_rerun",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "centering_tolerance": CENTERING_TOLERANCE,
        "simulator_steps": 0,
        "optimizer_steps": {"critic": 0, "actor": 0, "sac": 0},
        "original_failed_audit": str(ORIGINAL_AUDIT_PATH.resolve()),
        "original_failed_audit_sha256": _sha256(ORIGINAL_AUDIT_PATH),
        "splits": split_audits,
        "artifacts": artifacts,
        "all_data_gates_passed": all_data_gates_passed,
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
            str(ORIGINAL_SCRIPT_PATH.resolve()): _sha256(ORIGINAL_SCRIPT_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    REPAIR_AUDIT_PATH.write_text(
        json.dumps(repair_audit, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "repair_audit": str(REPAIR_AUDIT_PATH),
                "all_data_gates_passed": all_data_gates_passed,
                "maximum_centered_row_sum_error": {
                    split: split_audits[split][
                        "derived_maximum_centered_row_sum_error"
                    ]
                    for split in SPLITS
                },
            },
            indent=2,
        ),
        flush=True,
    )

    report = _train_critic(datasets, artifacts, base)
    print(
        json.dumps(
            {
                "critic_report": str(CRITIC_REPORT_PATH),
                "training_gates": report["training_gates"],
                "validation_gates": report["validation_gates"],
                "test_evaluated": report["test_evaluated"],
                "test_gates": report["test_gates"],
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
