"""Compare recurrent Critic heads on raw return-scale action values only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
from v10_candidates.recurrent_sac import (  # noqa: E402
    CriticHeadActivation,
    RecurrentQCritic,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


OBSERVATION_DIM = 13
ACTION_DIM = 1
SEQUENCE_STEPS = 8
ACTION_GRID = np.linspace(-1.0, 1.0, 9, dtype=np.float32)
TRAIN_CONTEXTS = 128
VALIDATION_CONTEXTS = 64
DEFAULT_STEPS = 2_000
LEARNING_RATE = 3e-3
DATA_SEED = 20260807
MODEL_SEEDS = (1701, 1702, 1703)
REPORT = ROOT / "reports" / "E1_RECURRENT_CRITIC_HEAD_SCALE_AUDIT.json"
OBSERVATION_PROFILE = (
    "global_target_task_local_interaction_robot_force_gaze_applied_k"
)
ACTION_PROFILE = "k_coupled_d_fixed_m_dk_m080_p120"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _contexts(rng: np.random.Generator, count: int) -> dict[str, np.ndarray]:
    observations = rng.normal(
        size=(count, SEQUENCE_STEPS, OBSERVATION_DIM)
    ).astype(np.float32)
    previous_actions = rng.uniform(
        -1.0, 1.0, size=(count, SEQUENCE_STEPS, ACTION_DIM)
    ).astype(np.float32)
    state_signal = (
        0.75 * observations[:, -1, 0]
        + 0.35 * observations[:, :, 1].mean(axis=1)
        - 0.25 * previous_actions[:, -1, 0]
    )
    optimum = np.clip(np.tanh(state_signal), -0.95, 0.95).astype(np.float32)
    severity = 1.0 / (
        1.0
        + np.exp(
            -(
                0.80 * observations[:, -1, 2]
                + 0.30 * np.abs(observations[:, :, 3]).mean(axis=1)
            )
        )
    )
    state_value = (-500.0 - 1_650.0 * severity).astype(np.float32)
    targets = state_value[:, None] - 420.0 * (
        ACTION_GRID[None, :] - optimum[:, None]
    ) ** 2
    targets = np.clip(targets, -3_000.0, -500.0).astype(np.float32)
    return {
        "observations": observations,
        "previous_actions": previous_actions,
        "optimum": optimum,
        "targets": targets,
    }


def _predict_grid(
    model: RecurrentQCritic,
    data: dict[str, np.ndarray],
    *,
    require_action_gradient: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    observations = torch.as_tensor(data["observations"])
    previous_actions = torch.as_tensor(data["previous_actions"])
    encoded, _ = model.encode(observations, previous_actions)
    final_encoded = encoded[:, -1:].expand(-1, len(ACTION_GRID), -1)
    actions = torch.as_tensor(ACTION_GRID).reshape(1, -1, 1).expand(
        len(observations), -1, -1
    )
    if require_action_gradient:
        actions = actions.clone().requires_grad_(True)
    predictions = model.values_from_encoded(final_encoded, actions).squeeze(-1)
    gradients = None
    if require_action_gradient:
        gradients = torch.autograd.grad(predictions.sum(), actions)[0]
    first_linear = model.value[0]
    preactivation = first_linear(torch.cat((final_encoded, actions), dim=-1))
    return (
        predictions.detach().cpu().numpy().astype(np.float64),
        None
        if gradients is None
        else gradients.detach().cpu().numpy().astype(np.float64),
        preactivation.detach().cpu().numpy().astype(np.float64),
    )


def _pearson(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    if float(np.std(first)) == 0.0 or float(np.std(second)) == 0.0:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def _fit_one(
    activation: CriticHeadActivation,
    seed: int,
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    steps: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = RecurrentQCritic(
        OBSERVATION_DIM,
        ACTION_DIM,
        hidden_dim=32,
        head_dim=32,
        head_activation=activation,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    observations = torch.as_tensor(train["observations"])
    previous_actions = torch.as_tensor(train["previous_actions"])
    targets = torch.as_tensor(train["targets"])
    grid = torch.as_tensor(ACTION_GRID).reshape(1, -1, 1)
    initial_loss = None
    for _ in range(steps):
        encoded, _ = model.encode(observations, previous_actions)
        final_encoded = encoded[:, -1:].expand(-1, len(ACTION_GRID), -1)
        actions = grid.expand(len(observations), -1, -1)
        predicted = model.values_from_encoded(final_encoded, actions).squeeze(-1)
        loss = torch.mean((predicted - targets).square())
        if initial_loss is None:
            initial_loss = float(loss.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{activation} Critic became non-finite")

    predicted, gradients, preactivation = _predict_grid(
        model, validation, require_action_gradient=True
    )
    assert gradients is not None
    truth = validation["targets"].astype(np.float64)
    true_centered = truth - truth.mean(axis=1, keepdims=True)
    predicted_centered = predicted - predicted.mean(axis=1, keepdims=True)
    true_best = np.argmax(truth, axis=1)
    selected = np.argmax(predicted, axis=1)
    regrets = truth[np.arange(len(truth)), true_best] - truth[
        np.arange(len(truth)), selected
    ]
    if activation == "tanh":
        derivative = 1.0 - np.tanh(preactivation) ** 2
    elif activation == "silu":
        sigmoid = 1.0 / (1.0 + np.exp(-np.clip(preactivation, -60.0, 60.0)))
        derivative = sigmoid * (1.0 + preactivation * (1.0 - sigmoid))
    else:
        derivative = (preactivation > 0.0).astype(np.float64)
    return {
        "seed": seed,
        "initial_mse": initial_loss,
        "final_training_mse": float(loss.detach()),
        "validation_rmse": float(np.sqrt(np.mean((predicted - truth) ** 2))),
        "validation_centered_rmse": float(
            np.sqrt(np.mean((predicted_centered - true_centered) ** 2))
        ),
        "validation_action_contrast_correlation": _pearson(
            predicted_centered, true_centered
        ),
        "per_history_grid_selection_accuracy": float(np.mean(selected == true_best)),
        "per_history_mean_regret": float(np.mean(regrets)),
        "per_history_median_regret": float(np.median(regrets)),
        "predicted_action_span_median": float(
            np.median(np.ptp(predicted, axis=1))
        ),
        "absolute_dq_da_median": float(np.median(np.abs(gradients))),
        "absolute_preactivation_gt3_fraction": float(
            np.mean(np.abs(preactivation) > 3.0)
        ),
        "near_zero_activation_derivative_fraction": float(
            np.mean(np.abs(derivative) < 1e-3)
        ),
        "selected_action_counts": {
            f"{float(action):+.2f}": int(np.sum(selected == index))
            for index, action in enumerate(ACTION_GRID)
        },
        "all_finite": bool(
            np.isfinite(predicted).all()
            and np.isfinite(gradients).all()
            and np.isfinite(preactivation).all()
        ),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "validation_rmse",
        "validation_centered_rmse",
        "validation_action_contrast_correlation",
        "per_history_grid_selection_accuracy",
        "per_history_mean_regret",
        "predicted_action_span_median",
        "absolute_dq_da_median",
        "absolute_preactivation_gt3_fraction",
        "near_zero_activation_derivative_fraction",
    )
    return {
        name: {
            "mean": float(np.mean([row[name] for row in rows])),
            "minimum": float(np.min([row[name] for row in rows])),
            "maximum": float(np.max([row[name] for row in rows])),
        }
        for name in metric_names
    }


def run(steps: int, report_path: Path) -> dict[str, Any]:
    if steps <= 0:
        raise ValueError("steps must be positive")
    rng = np.random.default_rng(DATA_SEED)
    train = _contexts(rng, TRAIN_CONTEXTS)
    validation = _contexts(rng, VALIDATION_CONTEXTS)
    results: dict[str, Any] = {}
    for activation in ("tanh", "silu"):
        rows = [
            _fit_one(activation, seed, train, validation, steps)
            for seed in MODEL_SEEDS
        ]
        results[activation] = {"runs": rows, "aggregate": _aggregate(rows)}

    # This isolated numerical audit has no patient policy pass/fail gate.
    assert_patient_specific_primary_gates({})
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": OBSERVATION_PROFILE,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": ACTION_PROFILE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Critic-only synthetic scale audit; no environment, Actor, SAC, "
            "patient, reward, observation, or action-contract update"
        ),
        "contract": {
            "observation_dim": OBSERVATION_DIM,
            "sequence_steps": SEQUENCE_STEPS,
            "action_grid": ACTION_GRID.astype(float).tolist(),
            "training_contexts": TRAIN_CONTEXTS,
            "validation_contexts": VALIDATION_CONTEXTS,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "updates": steps,
            "raw_target_minimum": float(
                min(train["targets"].min(), validation["targets"].min())
            ),
            "raw_target_maximum": float(
                max(train["targets"].max(), validation["targets"].max())
            ),
            "loss": "unscaled mean squared error",
        },
        "seeds": {"data": DATA_SEED, "models": list(MODEL_SEEDS)},
        "results": results,
        "primary_gate": None,
        "provenance": {
            "script_sha256": _sha256(Path(__file__)),
            "recurrent_sac_sha256": _sha256(
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py"
            ),
            "stage1_sac_sha256": _sha256(
                ROOT / "src" / "v10_candidates" / "stage1_sac.py"
            ),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    report = run(args.steps, args.report)
    summary = {
        name: values["aggregate"] for name, values in report["results"].items()
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    print(f"[INFO] report={args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
