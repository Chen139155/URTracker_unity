"""Train a same-state seven-action ranker without accessing the final test split."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.patient_task_critic import (  # noqa: E402
    SequentialTwinTaskCritic,
    action_selection_summary,
    pairwise_action_ranking_loss,
    trainable_parameter_count,
)
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "v10_default.yaml"
CONTRACT_PATH = ROOT / "docs" / "V10_SAME_STATE_ACTION_RANKING_CONTRACT.md"
MODEL_SOURCE_PATH = ROOT / "src" / "v10_candidates" / "patient_task_critic.py"
TRAIN_PATH = (
    ROOT / "reports" / "E1_MATCHED_PATIENT_TASK_BRANCH_TRAIN_FLOAT64_CENTERED_DATASET.npz"
)
VALIDATION_PATH = (
    ROOT / "reports" / "E1_MATCHED_PATIENT_TASK_BRANCH_VALIDATION_FLOAT64_CENTERED_DATASET.npz"
)
REPORT_PATH = ROOT / "reports" / "E1_SAME_STATE_ACTION_RANKING_SEED5701.json"
MODEL_PATH = REPORT_PATH.with_suffix(".ranker_model.pt")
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


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.array(archive[name], copy=True) for name in archive.files}


def _standardize(
    train_history: np.ndarray,
    validation_history: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(train_history.reshape(-1, train_history.shape[-1]), axis=0)
    std = np.std(train_history.reshape(-1, train_history.shape[-1]), axis=0)
    std = np.where(std > 1.0e-6, std, 1.0)
    return (
        ((train_history - mean) / std).astype(np.float32),
        ((validation_history - mean) / std).astype(np.float32),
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
                measured_difference = float(measured_row[left] - measured_row[right])
                if measured_difference == 0.0:
                    continue
                score_difference = float(score_row[left] - score_row[right])
                correct += int(np.sign(score_difference) == np.sign(measured_difference))
                count += 1
    return float(correct / count)


def _evaluate(data: dict[str, np.ndarray], scores: np.ndarray) -> dict[str, Any]:
    returns = data["empirical_returns"].astype(np.float64)
    selection = action_selection_summary(
        returns,
        scores,
        data["residual_action_grid"],
        data["phenotype_names"],
    ).summary
    best_fixed_index = int(selection["best_shared_index"])
    uniform_random = np.mean(returns, axis=1)
    fixed = returns[:, best_fixed_index]
    selected_indices = np.argmax(scores, axis=1)
    selected = returns[np.arange(len(returns)), selected_indices]
    return {
        "pair_order_accuracy": _pair_accuracy(returns, scores),
        "selection": selection,
        "uniform_random_mean_gain_over_best_fixed": float(np.mean(uniform_random - fixed)),
        "selected_mean_gain_over_uniform_random": float(np.mean(selected - uniform_random)),
    }


def run() -> int:
    if REPORT_PATH.exists() or MODEL_PATH.exists():
        raise FileExistsError("same-state action-ranking artifact already exists")
    train = _load(TRAIN_PATH)
    validation = _load(VALIDATION_PATH)
    train_history, validation_history, feature_mean, feature_std = _standardize(
        train["histories"].astype(np.float64),
        validation["histories"].astype(np.float64),
    )
    action_grid = train["normalized_action_grid"].astype(np.float32)
    train_returns = train["empirical_returns"].astype(np.float32)

    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = SequentialTwinTaskCritic(train_history.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(MODEL_SEED)
    losses = []
    maximum_gradient_norm = 0.0
    for _ in range(TRAINING_UPDATES):
        indices = rng.integers(0, len(train_history), size=STATE_BATCH_SIZE)
        histories = np.repeat(train_history[indices], 7, axis=0)
        actions = np.tile(action_grid, (STATE_BATCH_SIZE, 1))
        measured = torch.as_tensor(train_returns[indices], dtype=torch.float32)
        first, second = model(
            torch.as_tensor(histories, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.float32),
        )
        first = first.reshape(STATE_BATCH_SIZE, 7)
        second = second.reshape(STATE_BATCH_SIZE, 7)
        loss = 0.5 * (
            pairwise_action_ranking_loss(first, measured)
            + pairwise_action_ranking_loss(second, measured)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not np.isfinite(gradient_norm) or not bool(torch.isfinite(loss)):
            break
        optimizer.step()
        maximum_gradient_norm = max(maximum_gradient_norm, gradient_norm)
        losses.append(float(loss.detach()))

    training = _evaluate(train, _scores(model, train_history, action_grid))
    validation_metrics = _evaluate(
        validation, _scores(model, validation_history, action_grid)
    )
    selected = validation_metrics["selection"]
    validation_checks = {
        "selected_mean_gain_over_best_fixed_positive": selected[
            "mean_gain_over_best_shared"
        ] > 0.0,
        "selected_median_gain_over_best_fixed_nonnegative": selected[
            "median_gain_over_best_shared"
        ] >= 0.0,
        "mean_within_state_rank_correlation_positive": selected[
            "mean_within_state_spearman"
        ] > 0.0,
        "selected_return_better_than_uniform_random": validation_metrics[
            "selected_mean_gain_over_uniform_random"
        ] > 0.0,
        "unsupported_boundary_not_above_empirical_requirement": selected[
            "unsupported_boundary_fraction"
        ] <= selected["oracle_boundary_required_fraction"],
    }
    passed = len(losses) == TRAINING_UPDATES and all(validation_checks.values())
    checkpoint = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "model_state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "residual_action_grid": train["residual_action_grid"],
        "normalized_action_grid": action_grid,
        "validated": passed,
    }
    torch.save(checkpoint, MODEL_PATH)
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "same-state seven-action pairwise ranking",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "seed": MODEL_SEED,
        "training_updates": len(losses),
        "training_state_count": int(len(train_history)),
        "validation_state_count": int(len(validation_history)),
        "final_test_accessed": False,
        "trainable_parameters": trainable_parameter_count(model),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "maximum_preclip_gradient_norm": maximum_gradient_norm,
        "training": training,
        "validation": validation_metrics,
        "validation_checks": validation_checks,
        "validated": passed,
        "actor_training_started": False,
        "sac_training_started": False,
        "ranker_model": str(MODEL_PATH.resolve()),
        "ranker_model_sha256": _sha256(MODEL_PATH),
        "source_hashes": {
            str(CONFIG_PATH.resolve()): _sha256(CONFIG_PATH),
            str(CONTRACT_PATH.resolve()): _sha256(CONTRACT_PATH),
            str(MODEL_SOURCE_PATH.resolve()): _sha256(MODEL_SOURCE_PATH),
            str(TRAIN_PATH.resolve()): _sha256(TRAIN_PATH),
            str(VALIDATION_PATH.resolve()): _sha256(VALIDATION_PATH),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
        "decision": (
            "ranking learned; stop before separately approved Actor initialization"
            if passed
            else "ranking not learned; stop before Actor or SAC"
        ),
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "report": str(REPORT_PATH),
        "training_selection": training["selection"],
        "validation": validation_metrics,
        "validation_checks": validation_checks,
        "validated": passed,
        "decision": report["decision"],
    }, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(run())
