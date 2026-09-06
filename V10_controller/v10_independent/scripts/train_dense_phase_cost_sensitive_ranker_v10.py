"""Expand training phases and fit a return-gap-sensitive action ranker."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import scripts.train_session_split_same_state_ranker_v10 as branch_collector  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.cost_sensitive_action_ranker import (  # noqa: E402
    return_gap_weighted_pairwise_ranking_loss,
)
from v10_candidates.patient_task_critic import (  # noqa: E402
    SequentialTwinTaskCritic,
    action_selection_summary,
    trainable_parameter_count,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "v10_default.yaml"
CONTRACT_PATH = ROOT / "docs" / "V10_DENSE_PHASE_COST_SENSITIVE_RANKING_CONTRACT.md"
LOSS_SOURCE_PATH = ROOT / "src" / "v10_candidates" / "cost_sensitive_action_ranker.py"
MODEL_SOURCE_PATH = ROOT / "src" / "v10_candidates" / "patient_task_critic.py"
COLLECTOR_SOURCE_PATH = ROOT / "scripts" / "train_session_split_same_state_ranker_v10.py"
SOURCE_TRAIN_PATH = ROOT / "reports" / "E1_SESSION_SPLIT_MATCHED_BRANCH_TRAIN_DATASET.npz"
SOURCE_TRAIN_SHA256 = "23a15b5cf020e9716e9edb7fb4ddbb074f42605dd6af1dfd4144bc35b97f66be"

EXTENSION_PATHS = {
    "odd_pi_over_8_first_half": (
        ROOT / "reports" / "E1_DENSE_PHASE_MATCHED_BRANCH_EXTENSION_FIRST_HALF.npz"
    ),
    "odd_pi_over_8_second_half": (
        ROOT / "reports" / "E1_DENSE_PHASE_MATCHED_BRANCH_EXTENSION_SECOND_HALF.npz"
    ),
}
DENSE_TRAIN_PATH = ROOT / "reports" / "E1_DENSE_PHASE_MATCHED_BRANCH_TRAIN_DATASET.npz"
DATA_REPORT_PATH = ROOT / "reports" / "E1_DENSE_PHASE_MATCHED_BRANCH_DATA_AUDIT.json"
TRAINING_REPORT_PATH = ROOT / "reports" / "E1_DENSE_PHASE_COST_SENSITIVE_RANKING_SEED5701.json"
MODEL_PATH = TRAINING_REPORT_PATH.with_suffix(".ranker_model.pt")
CONFIRMATION_PATH = ROOT / "reports" / "E1_DENSE_PHASE_RANKER_CONFIRMATION_DATASET.npz"

EXISTING_PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
EXTENSION_PHASE_SHARDS = {
    "odd_pi_over_8_first_half": tuple(k * math.pi / 8.0 for k in (1, 3, 5, 7)),
    "odd_pi_over_8_second_half": tuple(k * math.pi / 8.0 for k in (9, 11, 13, 15)),
}
EXTENSION_SEED_BASES = {
    "odd_pi_over_8_first_half": 2026081400,
    "odd_pi_over_8_second_half": 2026081500,
}
TRAIN_PERIODS = (8.0, 11.0)
TRAIN_GAZE_POOL = frozenset(range(48))

CONFIRMATION_PHASES = tuple(k * math.pi / 16.0 for k in (1, 9, 17, 25))
CONFIRMATION_PERIODS = (8.75, 10.25)
CONFIRMATION_SEED_BASE = 2026081600
CONFIRMATION_GAZE_POOL = frozenset(range(56, 64))

MODEL_SEED = 5701
TRAINING_UPDATES = 600
STATE_BATCH_SIZE = 32
LEARNING_RATE = 1.0e-3


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.array(archive[name], copy=True) for name in archive.files}


def _collect_custom_split(
    *,
    split_name: str,
    artifact_name: str,
    phases: tuple[float, ...],
    periods: tuple[float, ...],
    seed_base: int,
    gaze_pool: frozenset[int],
) -> branch_collector.CollectedSplit:
    torch.set_num_threads(1)
    if split_name == "train":
        branch_collector.TRAIN_PHASES = phases
        branch_collector.TRAIN_PERIODS = periods
    elif split_name == "validation":
        branch_collector.VALIDATION_PHASES = phases
        branch_collector.VALIDATION_PERIODS = periods
    else:
        raise ValueError(f"unknown split: {split_name}")
    branch_collector.SPLIT_SEED_BASE[split_name] = int(seed_base)
    branch_collector.GAZE_SOURCE_POOLS[split_name] = frozenset(gaze_pool)
    result = branch_collector._collect_split(split_name)
    return branch_collector.CollectedSplit(
        name=artifact_name,
        arrays=result.arrays,
        audit={**result.audit, "artifact_name": artifact_name},
    )


def _collect_extension_worker(name: str) -> branch_collector.CollectedSplit:
    print(f"[COLLECT] {name} started", flush=True)
    result = _collect_custom_split(
        split_name="train",
        artifact_name=name,
        phases=EXTENSION_PHASE_SHARDS[name],
        periods=TRAIN_PERIODS,
        seed_base=EXTENSION_SEED_BASES[name],
        gaze_pool=TRAIN_GAZE_POOL,
    )
    print(
        f"[COLLECT] {name} finished: states={result.audit['state_count']} "
        f"passed={result.audit['passed']}",
        flush=True,
    )
    return result


def _write_dataset(
    path: Path,
    arrays: dict[str, np.ndarray],
    *,
    profile: str,
    audit: dict[str, Any],
    source_hashes: dict[str, str],
) -> dict[str, str]:
    manifest_path = path.with_suffix(".manifest.json")
    if path.exists() or manifest_path.exists():
        raise FileExistsError(f"dataset artifact already exists: {path}")
    np.savez_compressed(path, **arrays)
    base = V10EnvConfig.from_yaml(CONFIG_PATH)
    manifest = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": base.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": base.action_profile,
        "profile": profile,
        "dataset_path": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "audit": audit,
        "source_hashes": source_hashes,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return {
        "dataset": str(path.resolve()),
        "dataset_sha256": _sha256(path),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
    }


def _save_collected_extension(data: branch_collector.CollectedSplit, path: Path) -> dict[str, str]:
    return _write_dataset(
        path,
        data.arrays,
        profile="dense_phase_matched_branch_extension",
        audit=data.audit,
        source_hashes={
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(CONTRACT_PATH.resolve()): _sha256(CONTRACT_PATH),
            str(COLLECTOR_SOURCE_PATH.resolve()): _sha256(COLLECTOR_SOURCE_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    )


def _shared_grid_names() -> frozenset[str]:
    return frozenset({"normalized_action_grid", "residual_action_grid"})


def _combine_training_arrays(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    names = set(parts[0])
    if any(set(part) != names for part in parts[1:]):
        raise ValueError("training dataset arrays do not have equal fields")
    combined: dict[str, np.ndarray] = {}
    for name in sorted(names):
        if name in _shared_grid_names():
            reference = parts[0][name]
            if any(not np.array_equal(part[name], reference) for part in parts[1:]):
                raise ValueError(f"shared action grid differs across parts: {name}")
            combined[name] = np.array(reference, copy=True)
        else:
            combined[name] = np.concatenate([part[name] for part in parts], axis=0)

    state_count = len(combined["histories"])
    if state_count % 9 != 0:
        raise ValueError("combined state count is not divisible by nine phenotypes")
    combined["root_indices"] = np.repeat(
        np.arange(state_count // 9, dtype=np.int64),
        9,
    )
    return combined


def _dense_training_audit(
    arrays: dict[str, np.ndarray],
    extension_audits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    phases = arrays["phase_rad"].astype(np.float64)
    periods = arrays["period_seconds"].astype(np.float64)
    phenotypes = arrays["phenotype_names"]
    empirical = arrays["empirical_returns"].astype(np.float64)
    expected_phases = np.asarray((*EXISTING_PHASES, *sum(EXTENSION_PHASE_SHARDS.values(), ())))
    realized_phases = np.unique(phases)
    expected_names = {
        "balanced_low",
        "balanced_mid",
        "balanced_high",
        "shoulder_low_elbow_mid",
        "shoulder_mid_elbow_low",
        "shoulder_mid_elbow_high",
        "shoulder_high_elbow_mid",
        "shoulder_low_elbow_high",
        "shoulder_high_elbow_low",
    }
    phase_counts = {
        f"{phase:.12f}": int(np.sum(np.isclose(phases, phase, atol=1.0e-6)))
        for phase in expected_phases
    }
    selection = action_selection_summary(
        empirical,
        empirical,
        arrays["residual_action_grid"],
        phenotypes,
    ).summary
    gates = {
        "source_training_hash_exact": _sha256(SOURCE_TRAIN_PATH) == SOURCE_TRAIN_SHA256,
        "all_extension_audits_passed": all(
            bool(audit["passed"]) for audit in extension_audits.values()
        ),
        "state_count_216": len(arrays["histories"]) == 216,
        "all_twelve_phases_present": len(realized_phases) == 12
        and all(
            np.any(np.isclose(realized_phases, phase, atol=1.0e-6))
            for phase in expected_phases
        ),
        "eighteen_states_per_phase": all(count == 18 for count in phase_counts.values()),
        "all_nine_phenotypes_present": set(phenotypes.tolist()) == expected_names,
        "twenty_four_states_per_phenotype": all(
            int(np.sum(phenotypes == name)) == 24 for name in expected_names
        ),
        "two_training_periods_present": all(
            np.any(np.isclose(periods, period, atol=1.0e-6)) for period in TRAIN_PERIODS
        )
        and len(np.unique(periods)) == 2,
        "seven_actions_per_state": empirical.shape == (216, 7),
        "all_numeric_arrays_finite": all(
            np.all(np.isfinite(values))
            for values in arrays.values()
            if values.dtype.kind in "fiu"
        ),
        "centered_rows_exact": float(
            np.max(np.abs(np.sum(arrays["centered_returns"].astype(np.float64), axis=1)))
        )
        <= 1.0e-10,
        "gaze_sources_inside_training_pool": set(
            arrays["gaze_source_sequence_indices"].tolist()
        )
        <= TRAIN_GAZE_POOL,
        "individualized_action_value_present": selection["oracle_mean_gain_over_shared"] > 0.0,
        "multiple_empirical_optimal_actions": selection["oracle_unique_action_count"] > 1,
    }
    return {
        "state_count": int(len(arrays["histories"])),
        "branch_count": int(len(arrays["histories"]) * 7),
        "phase_counts": phase_counts,
        "phenotypes": sorted(set(phenotypes.tolist())),
        "periods_seconds": sorted(np.unique(periods).tolist()),
        "realized_gaze_sources": sorted(
            set(arrays["gaze_source_sequence_indices"].tolist())
        ),
        "exhaustive_best_action_result": selection,
        "extension_audits": extension_audits,
        "gates": gates,
        "passed": all(gates.values()),
    }


def _standardize(
    training_history: np.ndarray,
    evaluation_history: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(training_history.reshape(-1, training_history.shape[-1]), axis=0)
    std = np.std(training_history.reshape(-1, training_history.shape[-1]), axis=0)
    std = np.where(std > 1.0e-6, std, 1.0)
    return (
        ((training_history - mean) / std).astype(np.float32),
        ((evaluation_history - mean) / std).astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def _scores(
    model: SequentialTwinTaskCritic,
    histories: np.ndarray,
    actions: np.ndarray,
) -> np.ndarray:
    state_count = len(histories)
    repeated_history = np.repeat(histories, len(actions), axis=0)
    tiled_actions = np.tile(actions, (state_count, 1))
    model.eval()
    with torch.no_grad():
        first, second = model(
            torch.as_tensor(repeated_history, dtype=torch.float32),
            torch.as_tensor(tiled_actions, dtype=torch.float32),
        )
    return torch.minimum(first, second).cpu().numpy().reshape(state_count, 7)


def _pair_accuracy(returns: np.ndarray, scores: np.ndarray) -> float:
    correct = 0
    count = 0
    for measured_row, score_row in zip(returns, scores, strict=True):
        for left in range(7):
            for right in range(left + 1, 7):
                difference = float(measured_row[left] - measured_row[right])
                if difference == 0.0:
                    continue
                correct += int(
                    np.sign(float(score_row[left] - score_row[right])) == np.sign(difference)
                )
                count += 1
    return float(correct / count)


def _evaluate(arrays: dict[str, np.ndarray], scores: np.ndarray) -> dict[str, Any]:
    returns = arrays["empirical_returns"].astype(np.float64)
    selection = action_selection_summary(
        returns,
        scores,
        arrays["residual_action_grid"],
        arrays["phenotype_names"],
    ).summary
    best_fixed_index = int(selection["best_shared_index"])
    uniform_random = np.mean(returns, axis=1)
    fixed = returns[:, best_fixed_index]
    selected_indices = np.argmax(scores, axis=1)
    selected = returns[np.arange(len(returns)), selected_indices]
    gains = selected - fixed
    return {
        "pair_order_accuracy": _pair_accuracy(returns, scores),
        "selection": selection,
        "uniform_random_mean_gain_over_best_fixed": float(np.mean(uniform_random - fixed)),
        "selected_mean_gain_over_uniform_random": float(np.mean(selected - uniform_random)),
        "minimum_state_gain_over_best_fixed": float(np.min(gains)),
        "negative_state_count": int(np.sum(gains < 0.0)),
        "negative_gain_sum": float(np.sum(gains[gains < 0.0])),
        "nonnegative_gain_sum": float(np.sum(gains[gains >= 0.0])),
    }


def _selection_gates(metrics: dict[str, Any]) -> dict[str, bool]:
    selection = metrics["selection"]
    return {
        "selected_mean_gain_over_best_fixed_positive": selection[
            "mean_gain_over_best_shared"
        ]
        > 0.0,
        "selected_median_gain_over_best_fixed_nonnegative": selection[
            "median_gain_over_best_shared"
        ]
        >= 0.0,
        "mean_within_state_rank_correlation_positive": selection[
            "mean_within_state_spearman"
        ]
        > 0.0,
        "selected_return_better_than_uniform_random": metrics[
            "selected_mean_gain_over_uniform_random"
        ]
        > 0.0,
        "unsupported_boundary_not_above_empirical_requirement": selection[
            "unsupported_boundary_fraction"
        ]
        <= selection["oracle_boundary_required_fraction"],
    }


def _fit_model(
    training_arrays: dict[str, np.ndarray],
    evaluation_arrays: dict[str, np.ndarray],
) -> tuple[
    SequentialTwinTaskCritic,
    np.ndarray,
    np.ndarray,
    list[float],
    float,
    dict[str, Any],
    dict[str, Any],
]:
    training_history, evaluation_history, mean, std = _standardize(
        training_arrays["histories"].astype(np.float64),
        evaluation_arrays["histories"].astype(np.float64),
    )
    action_grid = training_arrays["normalized_action_grid"].astype(np.float32)
    measured_returns = training_arrays["empirical_returns"].astype(np.float32)

    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = SequentialTwinTaskCritic(training_history.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(MODEL_SEED)
    losses: list[float] = []
    maximum_gradient_norm = 0.0
    for _ in range(TRAINING_UPDATES):
        indices = rng.integers(0, len(training_history), size=STATE_BATCH_SIZE)
        histories = np.repeat(training_history[indices], 7, axis=0)
        actions = np.tile(action_grid, (STATE_BATCH_SIZE, 1))
        measured = torch.as_tensor(measured_returns[indices], dtype=torch.float32)
        first, second = model(
            torch.as_tensor(histories, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.float32),
        )
        first = first.reshape(STATE_BATCH_SIZE, 7)
        second = second.reshape(STATE_BATCH_SIZE, 7)
        loss = 0.5 * (
            return_gap_weighted_pairwise_ranking_loss(first, measured)
            + return_gap_weighted_pairwise_ranking_loss(second, measured)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not np.isfinite(gradient_norm) or not bool(torch.isfinite(loss)):
            break
        optimizer.step()
        maximum_gradient_norm = max(maximum_gradient_norm, gradient_norm)
        losses.append(float(loss.detach()))

    training_metrics = _evaluate(
        training_arrays,
        _scores(model, training_history, action_grid),
    )
    evaluation_metrics = _evaluate(
        evaluation_arrays,
        _scores(model, evaluation_history, action_grid),
    )
    return (
        model,
        mean,
        std,
        losses,
        maximum_gradient_norm,
        training_metrics,
        evaluation_metrics,
    )


def _subset_arrays(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    state_count = len(arrays["histories"])
    subset: dict[str, np.ndarray] = {}
    for name, values in arrays.items():
        subset[name] = (
            np.array(values, copy=True)
            if name in _shared_grid_names()
            else np.array(values[mask], copy=True)
        )
        if name not in _shared_grid_names() and len(values) != state_count:
            raise ValueError(f"state array has inconsistent length: {name}")
    return subset


def _run_phase_folds(arrays: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], bool]:
    phases = arrays["phase_rad"].astype(np.float64)
    unique_phases = sorted(float(value) for value in np.unique(phases))
    folds: list[dict[str, Any]] = []
    for phase in unique_phases:
        held_out = np.isclose(phases, phase, atol=1.0e-6)
        training = _subset_arrays(arrays, ~held_out)
        evaluation = _subset_arrays(arrays, held_out)
        (
            _,
            _,
            _,
            losses,
            maximum_gradient_norm,
            training_metrics,
            evaluation_metrics,
        ) = _fit_model(training, evaluation)
        gates = {
            "all_updates_completed": len(losses) == TRAINING_UPDATES,
            "loss_decreased": bool(losses and losses[-1] < losses[0]),
            **_selection_gates(evaluation_metrics),
        }
        fold = {
            "held_out_phase_rad": phase,
            "training_state_count": int(len(training["histories"])),
            "evaluation_state_count": int(len(evaluation["histories"])),
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "maximum_preclip_gradient_norm": maximum_gradient_norm,
            "training": training_metrics,
            "evaluation": evaluation_metrics,
            "gates": gates,
            "passed": all(gates.values()),
        }
        folds.append(fold)
        print(
            f"[FOLD] phase={phase:.6f} passed={fold['passed']} "
            f"mean_gain={evaluation_metrics['selection']['mean_gain_over_best_shared']:.6f}",
            flush=True,
        )
    return folds, all(bool(fold["passed"]) for fold in folds)


def _collect_confirmation() -> branch_collector.CollectedSplit:
    print("[COLLECT] untouched confirmation started", flush=True)
    result = _collect_custom_split(
        split_name="validation",
        artifact_name="dense_phase_untouched_confirmation",
        phases=CONFIRMATION_PHASES,
        periods=CONFIRMATION_PERIODS,
        seed_base=CONFIRMATION_SEED_BASE,
        gaze_pool=CONFIRMATION_GAZE_POOL,
    )
    print(
        f"[COLLECT] untouched confirmation finished: "
        f"states={result.audit['state_count']} passed={result.audit['passed']}",
        flush=True,
    )
    return result


def _confirmation_phase_gains(
    arrays: dict[str, np.ndarray],
    scores: np.ndarray,
) -> dict[str, float]:
    phases = arrays["phase_rad"].astype(np.float64)
    returns = arrays["empirical_returns"].astype(np.float64)
    selected = np.argmax(scores, axis=1)
    gains: dict[str, float] = {}
    for phase in sorted(float(value) for value in np.unique(phases)):
        mask = np.isclose(phases, phase, atol=1.0e-6)
        phase_returns = returns[mask]
        best_fixed = int(np.argmax(np.mean(phase_returns, axis=0)))
        phase_selected = selected[mask]
        measured = phase_returns[np.arange(len(phase_returns)), phase_selected]
        fixed = phase_returns[:, best_fixed]
        gains[f"{phase:.12f}"] = float(np.mean(measured - fixed))
    return gains


def _source_hashes() -> dict[str, str]:
    return {
        str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
        str(CONTRACT_PATH.resolve()): _sha256(CONTRACT_PATH),
        str(LOSS_SOURCE_PATH.resolve()): _sha256(LOSS_SOURCE_PATH),
        str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
        str(COLLECTOR_SOURCE_PATH.resolve()): _sha256(COLLECTOR_SOURCE_PATH),
        str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
    }


def main() -> None:
    if TRAINING_REPORT_PATH.exists() or MODEL_PATH.exists():
        raise FileExistsError("dense-phase ranker report or model already exists")
    if not SOURCE_TRAIN_PATH.exists() or _sha256(SOURCE_TRAIN_PATH) != SOURCE_TRAIN_SHA256:
        raise RuntimeError("source session-split training dataset hash mismatch")

    extension_data: dict[str, branch_collector.CollectedSplit] = {}
    missing = [name for name, path in EXTENSION_PATHS.items() if not path.exists()]
    for name, path in EXTENSION_PATHS.items():
        manifest_path = path.with_suffix(".manifest.json")
        if path.exists() != manifest_path.exists():
            raise RuntimeError(f"partial extension artifact exists: {path}")
        if path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            extension_data[name] = branch_collector.CollectedSplit(
                name=name,
                arrays=_load_arrays(path),
                audit=manifest["audit"],
            )

    if missing:
        with ProcessPoolExecutor(max_workers=len(missing)) as executor:
            futures = {
                executor.submit(_collect_extension_worker, name): name for name in missing
            }
            for future in as_completed(futures):
                name = futures[future]
                data = future.result()
                extension_data[name] = data
                _save_collected_extension(data, EXTENSION_PATHS[name])

    if set(extension_data) != set(EXTENSION_PATHS):
        raise RuntimeError("not all extension shards are available")

    source_arrays = _load_arrays(SOURCE_TRAIN_PATH)
    dense_arrays = _combine_training_arrays(
        [source_arrays, *(extension_data[name].arrays for name in EXTENSION_PHASE_SHARDS)]
    )
    dense_audit = _dense_training_audit(
        dense_arrays,
        {name: extension_data[name].audit for name in EXTENSION_PHASE_SHARDS},
    )
    if DENSE_TRAIN_PATH.exists() or DENSE_TRAIN_PATH.with_suffix(".manifest.json").exists():
        existing = _load_arrays(DENSE_TRAIN_PATH)
        if set(existing) != set(dense_arrays) or any(
            not np.array_equal(existing[name], dense_arrays[name]) for name in dense_arrays
        ):
            raise RuntimeError("existing dense training dataset differs from reconstruction")
        dense_artifact = {
            "dataset": str(DENSE_TRAIN_PATH.resolve()),
            "dataset_sha256": _sha256(DENSE_TRAIN_PATH),
            "manifest": str(DENSE_TRAIN_PATH.with_suffix('.manifest.json').resolve()),
            "manifest_sha256": _sha256(DENSE_TRAIN_PATH.with_suffix('.manifest.json')),
        }
    else:
        dense_artifact = _write_dataset(
            DENSE_TRAIN_PATH,
            dense_arrays,
            profile="dense_phase_matched_branch_training",
            audit=dense_audit,
            source_hashes={
                str(SOURCE_TRAIN_PATH.resolve()): _sha256(SOURCE_TRAIN_PATH),
                **{
                    str(path.resolve()): _sha256(path)
                    for path in EXTENSION_PATHS.values()
                },
                **_source_hashes(),
            },
        )

    data_report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "dense_phase_matched_same_state_training_data",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "source_training_dataset": {
            "path": str(SOURCE_TRAIN_PATH.resolve()),
            "sha256": _sha256(SOURCE_TRAIN_PATH),
            "recollected": False,
        },
        "extension_artifacts": {
            name: {
                "path": str(EXTENSION_PATHS[name].resolve()),
                "sha256": _sha256(EXTENSION_PATHS[name]),
            }
            for name in EXTENSION_PHASE_SHARDS
        },
        "dense_training_artifact": dense_artifact,
        "audit": dense_audit,
        "optimizer_steps": {"ranker": 0, "actor": 0, "sac": 0},
        "source_hashes": _source_hashes(),
    }
    if DATA_REPORT_PATH.exists():
        raise FileExistsError(f"data report already exists: {DATA_REPORT_PATH}")
    DATA_REPORT_PATH.write_text(
        json.dumps(data_report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "data_report": str(DATA_REPORT_PATH),
                "state_count": dense_audit["state_count"],
                "data_passed": dense_audit["passed"],
            },
            indent=2,
        ),
        flush=True,
    )
    if not dense_audit["passed"]:
        raise SystemExit(2)

    phase_folds, folds_passed = _run_phase_folds(dense_arrays)
    report: dict[str, Any] = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "dense_phase_return_gap_weighted_same_state_ranking",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "seed": MODEL_SEED,
        "training_updates_per_fit": TRAINING_UPDATES,
        "state_batch_size": STATE_BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "training_state_count": int(len(dense_arrays["histories"])),
        "phase_fold_count": len(phase_folds),
        "phase_folds": phase_folds,
        "all_training_phase_folds_passed": folds_passed,
        "consumed_session_split_validation_loaded": False,
        "historical_final_test_loaded": False,
        "full_model_fitted": False,
        "confirmation_collected": False,
        "confirmation": None,
        "validated": False,
        "actor_training_started": False,
        "sac_training_started": False,
        "optimizer_steps": {
            "phase_fold_ranker": len(phase_folds) * TRAINING_UPDATES,
            "full_ranker": 0,
            "actor": 0,
            "sac": 0,
        },
        "source_hashes": {
            **_source_hashes(),
            str(DENSE_TRAIN_PATH.resolve()): _sha256(DENSE_TRAIN_PATH),
        },
        "decision": (
            "training-only phase folds failed; stop before full model, confirmation, Actor, or SAC"
            if not folds_passed
            else "training-only phase folds passed; continue to frozen model and confirmation"
        ),
    }
    if not folds_passed:
        TRAINING_REPORT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"training_report": str(TRAINING_REPORT_PATH), "decision": report["decision"]}, indent=2))
        raise SystemExit(2)

    (
        model,
        feature_mean,
        feature_std,
        losses,
        maximum_gradient_norm,
        full_training_metrics,
        _,
    ) = _fit_model(dense_arrays, dense_arrays)
    report["full_model_fitted"] = True
    report["optimizer_steps"]["full_ranker"] = len(losses)
    report["full_training"] = {
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "maximum_preclip_gradient_norm": maximum_gradient_norm,
        "metrics": full_training_metrics,
    }

    confirmation = _collect_confirmation()
    confirmation_artifact = _write_dataset(
        CONFIRMATION_PATH,
        confirmation.arrays,
        profile="dense_phase_ranker_untouched_confirmation",
        audit=confirmation.audit,
        source_hashes=_source_hashes(),
    )
    report["confirmation_collected"] = True
    report["confirmation_artifact"] = confirmation_artifact

    training_history, confirmation_history, _, _ = _standardize(
        dense_arrays["histories"].astype(np.float64),
        confirmation.arrays["histories"].astype(np.float64),
    )
    del training_history
    action_grid = dense_arrays["normalized_action_grid"].astype(np.float32)
    confirmation_scores = _scores(model, confirmation_history, action_grid)
    confirmation_metrics = _evaluate(confirmation.arrays, confirmation_scores)
    aggregate_gates = _selection_gates(confirmation_metrics)
    phase_gains = _confirmation_phase_gains(confirmation.arrays, confirmation_scores)
    confirmation_gates = {
        "collector_passed": bool(confirmation.audit["passed"]),
        **aggregate_gates,
        "every_confirmation_phase_mean_gain_positive": all(
            gain > 0.0 for gain in phase_gains.values()
        ),
    }
    validated = len(losses) == TRAINING_UPDATES and all(confirmation_gates.values())
    checkpoint = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "model_state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "residual_action_grid": dense_arrays["residual_action_grid"],
        "normalized_action_grid": action_grid,
        "validated": validated,
    }
    torch.save(checkpoint, MODEL_PATH)
    report["ranker_model"] = str(MODEL_PATH.resolve())
    report["ranker_model_sha256"] = _sha256(MODEL_PATH)
    report["confirmation"] = {
        "metrics": confirmation_metrics,
        "mean_gain_by_phase": phase_gains,
        "gates": confirmation_gates,
        "passed": all(confirmation_gates.values()),
    }
    report["validated"] = validated
    report["decision"] = (
        "cost-sensitive ranker confirmed; stop before separately approved Actor initialization"
        if validated
        else "confirmation failed; stop before Actor or SAC"
    )
    TRAINING_REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "training_report": str(TRAINING_REPORT_PATH),
                "all_training_phase_folds_passed": folds_passed,
                "confirmation": report["confirmation"],
                "validated": validated,
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if validated else 2)


if __name__ == "__main__":
    main()
