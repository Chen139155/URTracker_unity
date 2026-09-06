"""Compare trained Critic action landscapes on identical validation states."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import SAC
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_policy.frozen_replay import load_frozen_behavior_replay


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def q_grid(model: SAC, observations: np.ndarray, actions: np.ndarray) -> np.ndarray:
    state_count = len(observations)
    action_count = len(actions)
    repeated = np.repeat(observations, action_count, axis=0)
    tiled = np.tile(actions, (state_count, 1))
    parts = []
    with torch.no_grad():
        for start in range(0, len(repeated), 8192):
            stop = min(start + 8192, len(repeated))
            states = torch.as_tensor(
                repeated[start:stop], dtype=torch.float32, device=model.device
            )
            action = torch.as_tensor(
                tiled[start:stop], dtype=torch.float32, device=model.device
            )
            first, second = model.critic(states, action)
            parts.append(
                torch.minimum(first, second).detach().cpu().numpy().reshape(-1)
            )
    return np.concatenate(parts).reshape(state_count, action_count)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_COMPACT_OBSERVABLE_FULL.npz"
        ),
    )
    parser.add_argument(
        "--reports",
        type=Path,
        nargs=3,
        default=[
            ROOT / "reports" / f"E1_FROZEN_BEHAVIOR_CRITIC_EFFECT_SEED{seed}.json"
            for seed in (4701, 4702, 4703)
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(ROOT / "reports" / "E1_FROZEN_BEHAVIOR_CRITIC_CROSS_SEED_AUDIT.json"),
    )
    args = parser.parse_args()

    config = V10EnvConfig.from_yaml(args.config)
    validation = load_frozen_behavior_replay(
        args.validation, split="validation", config=config
    )
    sample_seed = 20260804
    state_count = 8192
    indices = np.random.default_rng(sample_seed).choice(
        validation.size,
        size=state_count,
        replace=False,
        p=validation.probabilities,
    )
    observations = validation.dataset.arrays["observations"][indices]
    contract = ActionContract(config.action_profile)
    residual_grid = np.asarray(contract.calibration_residual_grid, dtype=np.float64)
    normalized_grid = np.asarray(
        [contract.residual_to_normalized([value]) for value in residual_grid],
        dtype=np.float32,
    )

    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    seeds = [int(report["seed"]) for report in reports]
    winner_rows = []
    winners_by_seed = []
    q_values_by_seed = []
    model_paths = []
    for report in reports:
        model_path = Path(report["critic_model"])
        model = SAC.load(str(model_path), device="cpu")
        values = q_grid(model, observations, normalized_grid)
        winners = np.argmax(values, axis=1)
        sorted_values = np.sort(values, axis=1)
        boundary = (winners == 0) | (winners == len(residual_grid) - 1)
        counts = np.bincount(winners, minlength=len(residual_grid))
        winner_rows.append(
            {
                "seed": int(report["seed"]),
                "winner_counts": {
                    f"{action:+.2f}": int(count)
                    for action, count in zip(residual_grid, counts, strict=True)
                },
                "lower_boundary_fraction": float(np.mean(winners == 0)),
                "upper_boundary_fraction": float(
                    np.mean(winners == len(residual_grid) - 1)
                ),
                "total_boundary_fraction": float(np.mean(boundary)),
                "median_best_minus_second_q_margin": float(
                    np.median(sorted_values[:, -1] - sorted_values[:, -2])
                ),
                "mean_best_minus_second_q_margin": float(
                    np.mean(sorted_values[:, -1] - sorted_values[:, -2])
                ),
            }
        )
        winners_by_seed.append(winners)
        q_values_by_seed.append(values)
        model_paths.append(model_path)

    winner_matrix = np.vstack(winners_by_seed)
    all_agree = np.all(winner_matrix == winner_matrix[:1], axis=0)
    pairwise = {}
    for left in range(len(seeds)):
        for right in range(left + 1, len(seeds)):
            pairwise[f"{seeds[left]}__{seeds[right]}"] = float(
                np.mean(winner_matrix[left] == winner_matrix[right])
            )
    majority = np.asarray(
        [np.bincount(winner_matrix[:, index], minlength=len(residual_grid)).argmax()
         for index in range(state_count)],
        dtype=np.int64,
    )
    majority_boundary = (majority == 0) | (majority == len(residual_grid) - 1)
    majority_counts = np.bincount(majority, minlength=len(residual_grid))

    aggregate_metrics = {
        "r_squared_mean": float(
            np.mean(
                [
                    report["final_validation"]["aggregate"][
                        "r_squared_against_mean_baseline"
                    ]
                    for report in reports
                ]
            )
        ),
        "pearson_mean": float(
            np.mean(
                [
                    report["final_validation"]["aggregate"][
                        "weighted_pearson_correlation"
                    ]
                    for report in reports
                ]
            )
        ),
        "spearman_mean": float(
            np.mean(
                [
                    report["final_validation"]["aggregate"][
                        "weighted_spearman_correlation"
                    ]
                    for report in reports
                ]
            )
        ),
        "predicted_best_delta_k_by_seed": {
            str(report["seed"]): report["final_validation"]["action_bins"][
                "predicted_best_delta_k"
            ]
            for report in reports
        },
        "measured_best_delta_k": reports[0]["final_validation"]["action_bins"][
            "measured_best_delta_k"
        ],
    }
    report = {
        "project": "V10",
        "timestamp": datetime.now().astimezone().isoformat(),
        "scope": "same_validation_states_cross_seed_critic_action_landscape",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "optimizer_steps": 0,
        "environment_steps": 0,
        "sample_seed": sample_seed,
        "sampled_state_count": state_count,
        "residual_grid": residual_grid.tolist(),
        "aggregate_return_prediction": aggregate_metrics,
        "per_seed_same_state_landscape": winner_rows,
        "pairwise_winner_agreement": pairwise,
        "all_three_winner_agreement_fraction": float(np.mean(all_agree)),
        "majority_winner_counts": {
            f"{action:+.2f}": int(count)
            for action, count in zip(residual_grid, majority_counts, strict=True)
        },
        "majority_boundary_fraction": float(np.mean(majority_boundary)),
        "interpretation": (
            "Return prediction passed the registered per-seed gates, but action "
            "selection is a separate unresolved question because the frozen replay "
            "does not contain same-state counterfactual outcomes."
        ),
        "actor_training_authorized": False,
        "source_hashes": {
            str(args.config.resolve()): sha256(args.config),
            str(args.validation.resolve()): sha256(args.validation),
            **{str(path.resolve()): sha256(path) for path in args.reports},
            **{str(path.resolve()): sha256(path) for path in model_paths},
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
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
                "aggregate_return_prediction": aggregate_metrics,
                "pairwise_winner_agreement": pairwise,
                "all_three_winner_agreement_fraction": report[
                    "all_three_winner_agreement_fraction"
                ],
                "majority_boundary_fraction": report[
                    "majority_boundary_fraction"
                ],
                "actor_training_authorized": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
