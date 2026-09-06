"""Run the smallest matched-state seven-action learnability check."""

from __future__ import annotations

import copy
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_constrained_complete_session_replay_v10 import _smoke_scenarios  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_history_critic import (  # noqa: E402
    DiscreteHistoryCritic,
    centered_action_returns,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_policy.complete_session import decision_repeat_steps  # noqa: E402
from v10_policy.replay_testbench import _sha256, load_replay_testbench  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
DATASET = ROOT / "reports" / "E1_SINGLE_TIMELINE_SEQUENTIAL_REPLAY_SMOKE.npz"
BRANCH_DATA = ROOT / "reports" / "E1_MINIMAL_DISCRETE_CRITIC_BRANCHES.npz"
REPORT = ROOT / "reports" / "E1_MINIMAL_DISCRETE_CRITIC_LEARNABILITY.json"
CONTRACT = ROOT / "docs" / "V10_MINIMAL_DISCRETE_CRITIC_LEARNABILITY_CONTRACT.md"
HISTORY_STEPS = 8
RESPONSE_STEPS = 4
TRAINING_UPDATES = 800
MODEL_SEED = 5701


def _macro_step(
    env: V10AssistEnv,
    action: np.ndarray,
    repeat_steps: int,
) -> tuple[np.ndarray, float, bool, bool, dict[str, Any], int]:
    discount = 1.0
    total = 0.0
    observation: np.ndarray | None = None
    info: dict[str, Any] = {}
    terminated = False
    truncated = False
    completed = 0
    for _ in range(repeat_steps):
        observation, reward, terminated, truncated, info = env.step(action)
        total += discount * float(reward)
        discount *= env.cfg.reward_discount_gamma
        completed += 1
        if terminated or truncated:
            break
    if observation is None:
        raise RuntimeError("macro step completed no physical step")
    return observation, total, terminated, truncated, info, completed


def _candidate_grid(config: V10EnvConfig) -> tuple[np.ndarray, np.ndarray]:
    contract = ActionContract(config.action_profile)
    residual = np.asarray(contract.calibration_residual_grid, dtype=np.float64)
    normalized = np.asarray(
        [contract.residual_to_normalized([value]) for value in residual],
        dtype=np.float32,
    )
    return residual, normalized


def _selected_local_checkpoints(
    arrays: dict[str, np.ndarray], indices: np.ndarray
) -> tuple[int, int]:
    eligible = [
        local
        for local, transition in enumerate(indices)
        if bool(arrays["action_changed"][transition])
        and local + 1 >= HISTORY_STEPS
        and local + RESPONSE_STEPS <= len(indices)
    ]
    if len(eligible) < 2:
        raise RuntimeError("each episode needs distinct first and last checkpoints")
    return int(eligible[0]), int(eligible[-1])


def _collect_branches(
    arrays: dict[str, np.ndarray], config: V10EnvConfig
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    residual_grid, normalized_grid = _candidate_grid(config)
    repeat_steps = decision_repeat_steps(config)
    macro_gamma = config.reward_discount_gamma**repeat_steps
    scenario_by_id = {
        scenario.scenario_id: scenario
        for scenario in _smoke_scenarios(11, 20260815)
    }
    histories: list[np.ndarray] = []
    previous_histories: list[np.ndarray] = []
    returns: list[np.ndarray] = []
    episode_metadata: list[int] = []
    step_metadata: list[int] = []
    split_metadata: list[int] = []
    outer_steps = 0
    maximum_observation_error = 0.0
    maximum_reward_error = 0.0
    gaze_mismatches = 0
    numerical_failures = 0
    force_limits = 0
    early_ends = 0

    for episode_id in np.unique(arrays["episode_ids"]):
        episode_id = int(episode_id)
        episode_position = int(
            np.flatnonzero(arrays["episode_episode_ids"] == episode_id)[0]
        )
        scenario_id = int(arrays["episode_scenario_ids"][episode_position])
        scenario = scenario_by_id[scenario_id]
        seed = int(arrays["episode_seeds"][episode_position])
        indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
        indices = indices[np.argsort(arrays["step_indices"][indices])]
        fit_local, check_local = _selected_local_checkpoints(arrays, indices)
        selected = {fit_local: 0, check_local: 1}
        env = V10AssistEnv(config, seed=seed)
        observation, _ = env.reset(
            seed=seed,
            options={
                "ability": scenario.ability,
                "behavior_profile": scenario.behavior_profile,
                "low_participation_recruitment_fraction": (
                    scenario.low_recruitment_fraction
                ),
                "initial_phase_rad": scenario.initial_phase_rad,
                "trajectory_period_seconds": scenario.trajectory_period_seconds,
            },
        )
        gaze_mismatches += int(
            env.gaze.source_sequence_index
            != int(arrays["episode_gaze_source_sequence_indices"][episode_position])
        )
        gaze_mismatches += int(
            env.gaze.source_start_index
            != int(arrays["episode_gaze_source_start_indices"][episode_position])
        )
        observation_history: list[np.ndarray] = []
        previous_action_history: list[np.ndarray] = []
        try:
            for local, transition in enumerate(indices):
                maximum_observation_error = max(
                    maximum_observation_error,
                    float(
                        np.max(
                            np.abs(observation - arrays["observations"][transition])
                        )
                    ),
                )
                observation_history.append(np.asarray(observation, dtype=np.float32))
                previous_action_history.append(
                    np.asarray(
                        arrays["previous_commanded_actions"][transition],
                        dtype=np.float32,
                    )
                )
                if local in selected:
                    action_returns: list[float] = []
                    for candidate in normalized_grid:
                        branch = copy.deepcopy(env)
                        branch_total = 0.0
                        branch_discount = 1.0
                        branch_ended = False
                        try:
                            for response_index in range(RESPONSE_STEPS):
                                _, reward, terminated, truncated, info, steps = _macro_step(
                                    branch, candidate, repeat_steps
                                )
                                outer_steps += steps
                                branch_total += branch_discount * reward
                                branch_discount *= macro_gamma
                                numerical_failures += int(bool(terminated))
                                force_limits += int(bool(info["robot_force_limited"]))
                                if terminated or truncated:
                                    branch_ended = bool(
                                        terminated
                                        or response_index < RESPONSE_STEPS - 1
                                    )
                                    break
                        finally:
                            branch.close()
                        early_ends += int(branch_ended)
                        action_returns.append(branch_total)
                    histories.append(
                        np.asarray(observation_history[-HISTORY_STEPS:], dtype=np.float32)
                    )
                    previous_histories.append(
                        np.asarray(
                            previous_action_history[-HISTORY_STEPS:], dtype=np.float32
                        )
                    )
                    returns.append(np.asarray(action_returns, dtype=np.float64))
                    episode_metadata.append(episode_id)
                    step_metadata.append(local)
                    split_metadata.append(selected[local])

                action = arrays["commanded_actions"][transition]
                next_observation, reward, terminated, truncated, _, steps = _macro_step(
                    env, action, repeat_steps
                )
                outer_steps += steps
                maximum_reward_error = max(
                    maximum_reward_error,
                    abs(reward - float(arrays["rewards"][transition])),
                )
                maximum_observation_error = max(
                    maximum_observation_error,
                    float(
                        np.max(
                            np.abs(
                                next_observation
                                - arrays["next_observations"][transition]
                            )
                        )
                    ),
                )
                observation = next_observation
                if terminated or truncated:
                    early_ends += int(local != len(indices) - 1)
                    break
        finally:
            env.close()

    result = {
        "histories": np.asarray(histories, dtype=np.float32),
        "previous_actions": np.asarray(previous_histories, dtype=np.float32),
        "measured_returns": np.asarray(returns, dtype=np.float64),
        "episode_ids": np.asarray(episode_metadata, dtype=np.int32),
        "step_indices": np.asarray(step_metadata, dtype=np.int16),
        "split_codes": np.asarray(split_metadata, dtype=np.int8),
        "residual_grid": residual_grid,
        "normalized_grid": normalized_grid,
    }
    audit = {
        "state_count": int(len(histories)),
        "fit_state_count": int(np.sum(result["split_codes"] == 0)),
        "later_check_state_count": int(np.sum(result["split_codes"] == 1)),
        "branch_count": int(len(histories) * len(residual_grid)),
        "simulator_outer_steps": int(outer_steps),
        "maximum_observation_reconstruction_error": maximum_observation_error,
        "maximum_reward_reconstruction_error": maximum_reward_error,
        "gaze_source_or_start_mismatch_count": gaze_mismatches,
        "numerical_failure_count": numerical_failures,
        "robot_force_limit_count": force_limits,
        "early_end_count": early_ends,
    }
    return result, audit


def _rank_correlation(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual_rank = np.argsort(np.argsort(actual, kind="mergesort"), kind="mergesort")
    predicted_rank = np.argsort(
        np.argsort(predicted, kind="mergesort"), kind="mergesort"
    )
    if np.std(actual_rank) == 0.0 or np.std(predicted_rank) == 0.0:
        return 0.0
    return float(np.corrcoef(actual_rank, predicted_rank)[0, 1])


def _selection_summary(
    measured: np.ndarray, predicted: np.ndarray, residual_grid: np.ndarray
) -> dict[str, Any]:
    selected = np.argmax(predicted, axis=1)
    shared = int(np.argmax(np.mean(measured, axis=0)))
    maxima = np.max(measured, axis=1)
    optimal = np.isclose(measured, maxima[:, None], rtol=0.0, atol=1e-9)
    selected_returns = measured[np.arange(len(measured)), selected]
    gains = selected_returns - measured[:, shared]
    correlations = np.asarray(
        [
            _rank_correlation(actual, estimate)
            for actual, estimate in zip(measured, predicted, strict=True)
        ]
    )
    return {
        "state_count": int(len(measured)),
        "best_shared_delta_k": float(residual_grid[shared]),
        "mean_rank_correlation": float(np.mean(correlations)),
        "exact_best_action_fraction": float(
            np.mean(optimal[np.arange(len(measured)), selected])
        ),
        "mean_selected_gain_over_best_shared": float(np.mean(gains)),
        "median_selected_gain_over_best_shared": float(np.median(gains)),
        "selected_action_counts": {
            f"{value:+.2f}": int(np.sum(selected == index))
            for index, value in enumerate(residual_grid)
        },
    }


def _fit(
    histories: np.ndarray,
    previous_actions: np.ndarray,
    returns: np.ndarray,
) -> tuple[DiscreteHistoryCritic, dict[str, Any]]:
    torch.set_num_threads(1)
    torch.manual_seed(MODEL_SEED)
    model = DiscreteHistoryCritic(19, 7, hidden_dim=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=3.0e-3)
    observation_tensor = torch.from_numpy(histories)
    previous_tensor = torch.from_numpy(previous_actions)
    raw_targets = centered_action_returns(torch.from_numpy(returns.astype(np.float32)))
    target_scale = torch.std(raw_targets)
    if not bool(torch.isfinite(target_scale)) or float(target_scale) <= 1e-8:
        raise RuntimeError("matched action returns contain no learnable variation")
    targets = raw_targets / target_scale
    losses: list[float] = []
    model.train()
    for _ in range(TRAINING_UPDATES):
        prediction = model(observation_tensor, previous_tensor)
        loss = F.mse_loss(prediction, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return model, {
        "updates": TRAINING_UPDATES,
        "learning_rate": 3.0e-3,
        "target_scale": float(target_scale),
        "first_20_mean_loss": float(np.mean(losses[:20])),
        "last_20_mean_loss": float(np.mean(losses[-20:])),
        "all_losses_finite": bool(np.isfinite(losses).all()),
    }


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError("minimal discrete Critic audit report already exists")
    dataset = load_replay_testbench(DATASET)
    config = V10EnvConfig.from_yaml(CONFIG)
    if BRANCH_DATA.exists():
        with np.load(BRANCH_DATA, allow_pickle=False) as stored:
            branches = {name: stored[name] for name in stored.files}
        collection = {
            "state_count": int(len(branches["histories"])),
            "fit_state_count": int(np.sum(branches["split_codes"] == 0)),
            "later_check_state_count": int(np.sum(branches["split_codes"] == 1)),
            "branch_count": int(
                len(branches["histories"]) * len(branches["residual_grid"])
            ),
            "resumed_complete_branch_artifact_after_process_timeout": True,
        }
    else:
        branches, collection = _collect_branches(dataset.arrays, config)
        collection["resumed_complete_branch_artifact_after_process_timeout"] = False
        np.savez_compressed(BRANCH_DATA, **branches)
    fit_mask = branches["split_codes"] == 0
    check_mask = branches["split_codes"] == 1
    model, fit = _fit(
        branches["histories"][fit_mask],
        branches["previous_actions"][fit_mask],
        branches["measured_returns"][fit_mask],
    )
    with torch.no_grad():
        predictions = model(
            torch.from_numpy(branches["histories"]),
            torch.from_numpy(branches["previous_actions"]),
        ).numpy()
    fit_summary = _selection_summary(
        branches["measured_returns"][fit_mask],
        predictions[fit_mask],
        branches["residual_grid"],
    )
    check_summary = _selection_summary(
        branches["measured_returns"][check_mask],
        predictions[check_mask],
        branches["residual_grid"],
    )
    gates = {
        "dataset_contract_matches": (
            dataset.manifest.get("configuration_revision") == CONFIGURATION_REVISION
            and dataset.manifest.get("observation_contract")
            == OBSERVATION_CONTRACT_VERSION
            and dataset.manifest.get("action_contract") == ACTION_CONTRACT_VERSION
        ),
        "exactly_two_distinct_states_per_episode": (
            collection["state_count"] == 36
            and collection["fit_state_count"] == 18
            and collection["later_check_state_count"] == 18
            and all(
                len(np.unique(branches["step_indices"][branches["episode_ids"] == episode]))
                == 2
                for episode in np.unique(branches["episode_ids"])
            )
        ),
        "complete_seven_action_branches": collection["branch_count"] == 252,
        "branch_artifact_shapes_and_values_valid": (
            branches["histories"].shape == (36, HISTORY_STEPS, 19)
            and branches["previous_actions"].shape == (36, HISTORY_STEPS, 1)
            and branches["measured_returns"].shape == (36, 7)
            and np.isfinite(branches["histories"]).all()
            and np.isfinite(branches["previous_actions"]).all()
            and np.isfinite(branches["measured_returns"]).all()
        ),
        "fit_completed_and_finite": (
            fit["updates"] == TRAINING_UPDATES and fit["all_losses_finite"]
        ),
        "fit_rank_correlation_at_least_0p95": (
            fit_summary["mean_rank_correlation"] >= 0.95
        ),
        "fit_exact_best_fraction_at_least_0p80": (
            fit_summary["exact_best_action_fraction"] >= 0.80
        ),
        "later_state_mean_gain_positive": (
            check_summary["mean_selected_gain_over_best_shared"] > 0.0
        ),
        "later_state_median_gain_nonnegative": (
            check_summary["median_selected_gain_over_best_shared"] >= 0.0
        ),
        "actor_sac_and_model_checkpoint_absent": True,
    }
    gates = {name: bool(value) for name, value in gates.items()}
    memorization_passed = bool(
        gates["fit_rank_correlation_at_least_0p95"]
        and gates["fit_exact_best_fraction_at_least_0p80"]
    )
    all_passed = all(gates.values())
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "minimal current-patient discrete seven-value Critic check",
        "contract": str(CONTRACT.resolve()),
        "source_complete_replay": str(DATASET.resolve()),
        "retained_small_branch_data": str(BRANCH_DATA.resolve()),
        "history_steps": HISTORY_STEPS,
        "history_seconds": HISTORY_STEPS * 0.5,
        "response_steps": RESPONSE_STEPS,
        "response_seconds": RESPONSE_STEPS * 0.5,
        "collection": collection,
        "fit": fit,
        "fit_selection": fit_summary,
        "same_patient_later_state_selection": (
            check_summary if memorization_passed else {"not_evaluated": True}
        ),
        "gates": gates,
        "memorization_passed": memorization_passed,
        "all_gates_passed": all_passed,
        "decision": (
            "eligible for a separately approved small closed-loop TD stage"
            if all_passed
            else "stop; do not expand data or start Actor/SAC"
        ),
        "optimizer_steps": TRAINING_UPDATES,
        "actor_training_started": False,
        "sac_training_started": False,
        "retained_model_checkpoint": False,
        "formal_validation_accessed": False,
        "final_test_accessed": False,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                CONFIG,
                DATASET,
                DATASET.with_suffix(".manifest.json"),
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "discrete_history_critic.py",
                Path(__file__),
                BRANCH_DATA,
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
                "report": str(REPORT),
                "memorization_passed": report["memorization_passed"],
                "all_gates_passed": report["all_gates_passed"],
                "fit_selection": report["fit_selection"],
                "same_patient_later_state_selection": report[
                    "same_patient_later_state_selection"
                ],
                "failed_gates": [
                    name for name, passed in report["gates"].items() if not passed
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
