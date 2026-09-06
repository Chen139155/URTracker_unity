"""Train and validate the frozen-data value--advantage reward Critic."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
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
from v10_candidates.value_advantage_critic import (  # noqa: E402
    RecurrentTwinValueAdvantageCritic,
)


DATASET = ROOT / "reports" / "E1_DK120_FORMAL_PAIRED_BRANCH_DATASET.npz"
COLLECTION_REPORT = ROOT / "reports" / "E1_DK120_FORMAL_PAIRED_BRANCH_COLLECTION.json"
REPORT = ROOT / "reports" / "E1_DK120_VALUE_ADVANTAGE_REWARD_CRITIC.json"
MODEL = ROOT / "reports" / "E1_DK120_VALUE_ADVANTAGE_REWARD_CRITIC.model.pt"
UPDATES = 1500
LEARNING_RATE = 3e-4
SEED = 2026080744


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and np.isclose(
            values[order[stop]], values[order[start]], rtol=0.0, atol=1e-12
        ):
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = _rankdata(left)
    right_rank = _rankdata(right)
    if np.std(left_rank) <= 1e-12 or np.std(right_rank) <= 1e-12:
        return 0.0
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def _selection_summary(
    scores: np.ndarray,
    measured: np.ndarray,
    residuals: np.ndarray,
) -> dict[str, Any]:
    selected = np.argmax(scores, axis=1)
    rows = np.arange(len(scores))
    shared = int(np.argmax(np.mean(measured, axis=0)))
    selected_values = measured[rows, selected]
    shared_values = measured[:, shared]
    random_values = np.mean(measured, axis=1)
    best_values = np.max(measured, axis=1)
    return {
        "mean_action_order_correlation": float(
            np.mean(
                [_spearman(scores[index], measured[index]) for index in rows]
            )
        ),
        "selected_gain_over_uniform_random": float(
            np.mean(selected_values - random_values)
        ),
        "selected_gain_over_best_shared": float(
            np.mean(selected_values - shared_values)
        ),
        "selected_mean_regret": float(np.mean(best_values - selected_values)),
        "exact_best_fraction": float(
            np.mean(selected == np.argmax(measured, axis=1))
        ),
        "best_shared_residual": float(residuals[shared]),
        "selected_residual_counts": {
            str(float(value)): int(np.sum(selected == index))
            for index, value in enumerate(residuals)
        },
    }


def _predictions(
    model: RecurrentTwinValueAdvantageCritic,
    observations: torch.Tensor,
    previous_actions: torch.Tensor,
    candidates: torch.Tensor,
    *,
    value_mean: float,
    value_std: float,
    advantage_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        first_value, first_advantage, _ = model.first.decompose(
            observations, previous_actions, candidates
        )
        second_value, second_advantage, _ = model.second.decompose(
            observations, previous_actions, candidates
        )
        first = (
            first_value[:, None] * value_std
            + value_mean
            + first_advantage * advantage_std
        )
        second = (
            second_value[:, None] * value_std
            + value_mean
            + second_advantage * advantage_std
        )
        conservative = torch.minimum(first, second)
    return (
        first.cpu().numpy().astype(np.float64),
        second.cpu().numpy().astype(np.float64),
        conservative.cpu().numpy().astype(np.float64),
    )


def run() -> dict[str, Any]:
    if REPORT.exists() or MODEL.exists():
        raise FileExistsError("value--advantage reward-Critic artifact already exists")
    started = time.perf_counter()
    torch.set_num_threads(1)
    collection = json.loads(COLLECTION_REPORT.read_text(encoding="utf-8"))
    if (
        not collection.get("all_gates_passed")
        or _sha256(DATASET) != collection.get("dataset_sha256")
    ):
        raise RuntimeError("paired branch dataset is not eligible")
    arrays = _load_npz(DATASET)
    training = arrays["splits"] == "train"
    train_returns = arrays["discounted_return"][training]
    train_values = np.mean(train_returns, axis=1)
    train_advantages = train_returns - train_values[:, None]
    value_mean = float(np.mean(train_values))
    value_std = float(np.std(train_values))
    advantage_std = float(np.std(train_advantages))
    global_std = float(np.std(train_returns))
    if min(value_std, advantage_std, global_std) <= 1e-12:
        raise RuntimeError("reward decomposition has no usable variation")

    observations = torch.as_tensor(
        arrays["history_observations"][training], dtype=torch.float32
    )
    previous_actions = torch.as_tensor(
        arrays["history_previous_actions"][training], dtype=torch.float32
    )
    candidates = torch.as_tensor(
        arrays["candidate_normalized_actions"][training], dtype=torch.float32
    )
    value_targets = torch.as_tensor(
        (train_values - value_mean) / value_std, dtype=torch.float32
    )
    advantage_targets = torch.as_tensor(
        train_advantages / advantage_std, dtype=torch.float32
    )

    torch.manual_seed(SEED)
    model = RecurrentTwinValueAdvantageCritic(
        observations.shape[-1], candidates.shape[-1]
    )
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses: list[float] = []
    model.train()
    for _ in range(UPDATES):
        first_value, first_advantage, _ = model.first.decompose(
            observations, previous_actions, candidates
        )
        second_value, second_advantage, _ = model.second.decompose(
            observations, previous_actions, candidates
        )
        first_loss = 0.5 * (
            (first_value - value_targets).square().mean()
            + (first_advantage - advantage_targets).square().mean()
        )
        second_loss = 0.5 * (
            (second_value - value_targets).square().mean()
            + (second_advantage - advantage_targets).square().mean()
        )
        loss = 0.5 * (first_loss + second_loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    maximum_change = max(
        float(torch.max(torch.abs(old - new.detach())).cpu().item())
        for old, new in zip(before, model.parameters(), strict=True)
    )
    fit_finite = bool(
        np.all(np.isfinite(losses))
        and all(torch.isfinite(parameter).all() for parameter in model.parameters())
    )

    split_summaries: dict[str, Any] = {}
    twin_correlations: dict[str, tuple[float, float]] = {}
    for split in ("validation", "test"):
        selected = arrays["splits"] == split
        first, second, conservative = _predictions(
            model,
            torch.as_tensor(
                arrays["history_observations"][selected], dtype=torch.float32
            ),
            torch.as_tensor(
                arrays["history_previous_actions"][selected], dtype=torch.float32
            ),
            torch.as_tensor(
                arrays["candidate_normalized_actions"][selected], dtype=torch.float32
            ),
            value_mean=value_mean,
            value_std=value_std,
            advantage_std=advantage_std,
        )
        measured = arrays["discounted_return"][selected]
        split_summaries[split] = _selection_summary(
            conservative,
            measured,
            arrays["candidate_residuals"][np.flatnonzero(selected)[0]],
        )
        twin_correlations[split] = (
            float(
                np.mean(
                    [_spearman(first[index], measured[index]) for index in range(len(first))]
                )
            ),
            float(
                np.mean(
                    [_spearman(second[index], measured[index]) for index in range(len(second))]
                )
            ),
        )
        split_summaries[split]["first_twin_action_order_correlation"] = (
            twin_correlations[split][0]
        )
        split_summaries[split]["second_twin_action_order_correlation"] = (
            twin_correlations[split][1]
        )

    gates = {
        "scale_diagnosis_confirms_action_signal_is_subordinate": (
            advantage_std / global_std < 0.10
        ),
        "fit_finite_changed_and_loss_decreased": bool(
            fit_finite and maximum_change > 0.0 and losses[-1] < losses[0]
        ),
    }
    for split in ("validation", "test"):
        row = split_summaries[split]
        gates[f"{split}_both_twins_rank_actions_positive"] = bool(
            row["first_twin_action_order_correlation"] > 0.0
            and row["second_twin_action_order_correlation"] > 0.0
        )
        gates[f"{split}_selection_beats_uniform_random"] = bool(
            row["selected_gain_over_uniform_random"] > 0.0
        )
        gates[f"{split}_selection_beats_best_shared"] = bool(
            row["selected_gain_over_best_shared"] > 0.0
        )
    all_gates = bool(all(gates.values()))
    if all_gates:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "value_mean": value_mean,
                "value_std": value_std,
                "advantage_std": advantage_std,
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "action_contract": ACTION_CONTRACT_VERSION,
                "source_dataset_sha256": _sha256(DATASET),
            },
            MODEL,
        )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "frozen-data recurrent value--advantage reward Critic",
        "actor_updates": 0,
        "sac_updates": 0,
        "simulator_episodes": 0,
        "scale_diagnosis": {
            "global_reward_std": global_std,
            "between_history_value_std": value_std,
            "within_history_advantage_std": advantage_std,
            "within_to_global_ratio": advantage_std / global_std,
            "mean_action_range": float(np.mean(np.ptp(train_returns, axis=1))),
            "median_action_range": float(np.median(np.ptp(train_returns, axis=1))),
        },
        "training_contract": {
            "updates": UPDATES,
            "learning_rate": LEARNING_RATE,
            "gradient_clip_norm": 1.0,
            "value_and_advantage_losses_equal_weight": True,
            "advantage_centered_over_eight_candidate_actions": True,
        },
        "fit": {
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "maximum_parameter_change": maximum_change,
            "all_finite": fit_finite,
        },
        **split_summaries,
        "gates": gates,
        "all_gates_passed": all_gates,
        "failed_gates": [name for name, value in gates.items() if not value],
        "model_retained": MODEL.exists(),
        "sac_integration_authorized": all_gates,
        "dataset": str(DATASET.resolve()),
        "dataset_sha256": _sha256(DATASET),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                DATASET,
                COLLECTION_REPORT,
                ROOT / "src" / "v10_candidates" / "value_advantage_critic.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": report["failed_gates"],
                "report": str(REPORT),
                "model_retained": report["model_retained"],
                "sac_integration_authorized": report[
                    "sac_integration_authorized"
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
