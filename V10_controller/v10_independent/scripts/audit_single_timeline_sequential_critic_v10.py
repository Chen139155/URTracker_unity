"""Run the approved small Critic-only audit on valid sequential replay."""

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
from v10_candidates.recurrent_sac import RecurrentTwinCritic  # noqa: E402
from v10_env.behavior import BEHAVIOR_PROFILE_NAMES  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.env import V10AssistEnv  # noqa: E402
from v10_policy.complete_session import decision_repeat_steps  # noqa: E402
from v10_policy.replay_testbench import _sha256, load_replay_testbench  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
DATASET = ROOT / "reports" / "E1_SINGLE_TIMELINE_SEQUENTIAL_REPLAY_SMOKE.npz"
REPORT = ROOT / "reports" / "E1_SINGLE_TIMELINE_SEQUENTIAL_CRITIC_AUDIT.json"
CONTRACT = ROOT / "docs" / "V10_SINGLE_TIMELINE_SEQUENTIAL_CRITIC_AUDIT_CONTRACT.md"
CHECK_EPISODES = (0, 1, 8, 9, 16, 17)
HISTORY_STEPS = 8
RESPONSE_STEPS = 4
TRAINING_UPDATES = 600
BATCH_SIZE = 32
LEARNING_RATE = 1.0e-3
MODEL_SEED = 5701


def _discounted_response_returns(
    rewards: np.ndarray, starts: np.ndarray, macro_gamma: float
) -> np.ndarray:
    discounts = macro_gamma ** np.arange(RESPONSE_STEPS, dtype=np.float64)
    return np.asarray(
        [np.sum(discounts * rewards[start : start + RESPONSE_STEPS]) for start in starts],
        dtype=np.float32,
    )


def _sample_indices(arrays: dict[str, np.ndarray], episode_ids: set[int]) -> np.ndarray:
    selected: list[int] = []
    for episode_id in sorted(episode_ids):
        indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
        indices = indices[np.argsort(arrays["step_indices"][indices])]
        for local_index in np.flatnonzero(arrays["action_changed"][indices]):
            if local_index + 1 < HISTORY_STEPS:
                continue
            if local_index + RESPONSE_STEPS > len(indices):
                continue
            selected.append(int(indices[local_index]))
    return np.asarray(selected, dtype=np.int64)


def _make_samples(
    arrays: dict[str, np.ndarray], starts: np.ndarray, macro_gamma: float
) -> dict[str, np.ndarray]:
    observations: list[np.ndarray] = []
    previous_actions: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    targets: list[float] = []
    for start in starts:
        episode_id = int(arrays["episode_ids"][start])
        episode_indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
        episode_indices = episode_indices[np.argsort(arrays["step_indices"][episode_indices])]
        local = int(np.flatnonzero(episode_indices == start)[0])
        history_indices = episode_indices[local - HISTORY_STEPS + 1 : local + 1]
        observations.append(arrays["observations"][history_indices])
        previous_actions.append(arrays["previous_commanded_actions"][history_indices])
        actions.append(arrays["commanded_actions"][start])
        targets.append(
            float(
                _discounted_response_returns(
                    arrays["rewards"], np.asarray([start]), macro_gamma
                )[0]
            )
        )
    return {
        "observations": np.asarray(observations, dtype=np.float32),
        "previous_actions": np.asarray(previous_actions, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "targets": np.asarray(targets, dtype=np.float32),
        "transition_indices": starts.copy(),
    }


def _critic_values(
    model: RecurrentTwinCritic,
    observations: torch.Tensor,
    previous_actions: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    first_encoded, _ = model.first.encode(observations, previous_actions)
    second_encoded, _ = model.second.encode(observations, previous_actions)
    action_sequence = actions.unsqueeze(1)
    first = model.first.values_from_encoded(first_encoded[:, -1:], action_sequence)[:, 0, 0]
    second = model.second.values_from_encoded(second_encoded[:, -1:], action_sequence)[:, 0, 0]
    return first, second


def _fit_critic(samples: dict[str, np.ndarray]) -> tuple[RecurrentTwinCritic, dict[str, Any]]:
    np_rng = np.random.default_rng(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    model = RecurrentTwinCritic(19, 1, hidden_dim=32, head_dim=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    target_mean = float(np.mean(samples["targets"]))
    target_std = float(np.std(samples["targets"]))
    if target_std <= 1e-8:
        raise RuntimeError("training response-return targets have no variation")
    normalized_targets = (samples["targets"] - target_mean) / target_std
    observations = torch.from_numpy(samples["observations"])
    previous_actions = torch.from_numpy(samples["previous_actions"])
    actions = torch.from_numpy(samples["actions"])
    targets = torch.from_numpy(normalized_targets.astype(np.float32))
    losses: list[float] = []
    gradients_finite = True
    model.train()
    for _ in range(TRAINING_UPDATES):
        batch = np_rng.integers(0, len(targets), size=min(BATCH_SIZE, len(targets)))
        index = torch.from_numpy(batch.astype(np.int64))
        first, second = _critic_values(
            model,
            observations[index],
            previous_actions[index],
            actions[index],
        )
        loss = F.mse_loss(first, targets[index]) + F.mse_loss(second, targets[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients_finite = gradients_finite and all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return model, {
        "sample_count": int(len(targets)),
        "updates": TRAINING_UPDATES,
        "batch_size": min(BATCH_SIZE, len(targets)),
        "learning_rate": LEARNING_RATE,
        "target_mean": target_mean,
        "target_std": target_std,
        "first_20_mean_loss": float(np.mean(losses[:20])),
        "last_20_mean_loss": float(np.mean(losses[-20:])),
        "all_losses_finite": bool(np.isfinite(losses).all()),
        "all_gradients_finite": gradients_finite,
    }


def _macro_step(
    env: V10AssistEnv,
    action: np.ndarray,
    repeat_steps: int,
) -> tuple[np.ndarray, float, bool, bool, dict[str, Any], int]:
    discount = 1.0
    block_return = 0.0
    observation: np.ndarray | None = None
    info: dict[str, Any] = {}
    terminated = False
    truncated = False
    steps = 0
    for _ in range(repeat_steps):
        observation, reward, terminated, truncated, info = env.step(action)
        block_return += discount * float(reward)
        discount *= env.cfg.reward_discount_gamma
        steps += 1
        if terminated or truncated:
            break
    assert observation is not None
    return observation, block_return, terminated, truncated, info, steps


def _candidate_grid(config: V10EnvConfig) -> tuple[np.ndarray, np.ndarray]:
    contract = ActionContract(config.action_profile)
    residuals = np.asarray(contract.calibration_residual_grid, dtype=np.float64)
    normalized = np.asarray(
        [contract.residual_to_normalized([value]) for value in residuals],
        dtype=np.float32,
    )
    return residuals, normalized


def _collect_same_state_check(
    arrays: dict[str, np.ndarray], config: V10EnvConfig
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    residuals, candidates = _candidate_grid(config)
    macro_gamma = config.reward_discount_gamma ** decision_repeat_steps(config)
    scenario_by_id = {scenario.scenario_id: scenario for scenario in _smoke_scenarios(11, 20260815)}
    histories: list[np.ndarray] = []
    previous_histories: list[np.ndarray] = []
    measured_returns: list[np.ndarray] = []
    episode_metadata: list[int] = []
    step_metadata: list[int] = []
    simulator_outer_steps = 0
    numerical_failures = 0
    robot_force_limits = 0
    early_ends = 0
    maximum_reconstruction_error = 0.0
    maximum_reward_error = 0.0
    gaze_source_mismatches = 0
    gaze_start_mismatches = 0

    for episode_id in CHECK_EPISODES:
        episode_position = int(np.flatnonzero(arrays["episode_episode_ids"] == episode_id)[0])
        scenario_id = int(arrays["episode_scenario_ids"][episode_position])
        scenario = scenario_by_id[scenario_id]
        seed = int(arrays["episode_seeds"][episode_position])
        indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
        indices = indices[np.argsort(arrays["step_indices"][indices])]
        env = V10AssistEnv(config, seed=seed)
        observation, _ = env.reset(
            seed=seed,
            options={
                "ability": scenario.ability,
                "behavior_profile": scenario.behavior_profile,
                "low_participation_recruitment_fraction": scenario.low_recruitment_fraction,
                "initial_phase_rad": scenario.initial_phase_rad,
                "trajectory_period_seconds": scenario.trajectory_period_seconds,
            },
        )
        gaze_source_mismatches += int(
            env.gaze.source_sequence_index
            != int(arrays["episode_gaze_source_sequence_indices"][episode_position])
        )
        gaze_start_mismatches += int(
            env.gaze.source_start_index
            != int(arrays["episode_gaze_source_start_indices"][episode_position])
        )
        observation_history: list[np.ndarray] = []
        previous_action_history: list[np.ndarray] = []
        try:
            for local_index, transition_index in enumerate(indices):
                maximum_reconstruction_error = max(
                    maximum_reconstruction_error,
                    float(np.max(np.abs(observation - arrays["observations"][transition_index]))),
                )
                observation_history.append(np.asarray(observation, dtype=np.float32))
                previous_action_history.append(
                    np.asarray(arrays["previous_commanded_actions"][transition_index], dtype=np.float32)
                )
                is_checkpoint = bool(
                    arrays["action_changed"][transition_index]
                    and local_index + 1 >= HISTORY_STEPS
                    and local_index + RESPONSE_STEPS <= len(indices)
                )
                if is_checkpoint:
                    branch_returns: list[float] = []
                    for candidate in candidates:
                        branch = copy.deepcopy(env)
                        total = 0.0
                        discount = 1.0
                        branch_ended_early = False
                        try:
                            for response_index in range(RESPONSE_STEPS):
                                _, block_return, terminated, truncated, info, steps = _macro_step(
                                    branch, candidate, decision_repeat_steps(config)
                                )
                                simulator_outer_steps += steps
                                total += discount * block_return
                                discount *= macro_gamma
                                numerical_failures += int(bool(terminated))
                                robot_force_limits += int(bool(info["robot_force_limited"]))
                                if terminated or truncated:
                                    branch_ended_early = bool(
                                        terminated
                                        or response_index < RESPONSE_STEPS - 1
                                    )
                                    break
                        finally:
                            branch.close()
                        early_ends += int(branch_ended_early)
                        branch_returns.append(total)
                    histories.append(np.asarray(observation_history[-HISTORY_STEPS:], dtype=np.float32))
                    previous_histories.append(
                        np.asarray(previous_action_history[-HISTORY_STEPS:], dtype=np.float32)
                    )
                    measured_returns.append(np.asarray(branch_returns, dtype=np.float64))
                    episode_metadata.append(episode_id)
                    step_metadata.append(local_index)

                action = arrays["commanded_actions"][transition_index]
                next_observation, block_return, terminated, truncated, _, steps = _macro_step(
                    env, action, decision_repeat_steps(config)
                )
                simulator_outer_steps += steps
                maximum_reward_error = max(
                    maximum_reward_error,
                    abs(block_return - float(arrays["rewards"][transition_index])),
                )
                maximum_reconstruction_error = max(
                    maximum_reconstruction_error,
                    float(np.max(np.abs(next_observation - arrays["next_observations"][transition_index]))),
                )
                observation = next_observation
                if terminated or truncated:
                    if local_index != len(indices) - 1:
                        early_ends += 1
                    break
        finally:
            env.close()
    result = {
        "histories": np.asarray(histories, dtype=np.float32),
        "previous_actions": np.asarray(previous_histories, dtype=np.float32),
        "measured_returns": np.asarray(measured_returns, dtype=np.float64),
        "episode_ids": np.asarray(episode_metadata, dtype=np.int32),
        "step_indices": np.asarray(step_metadata, dtype=np.int16),
        "residual_grid": residuals,
        "normalized_grid": candidates,
    }
    audit = {
        "checkpoint_count": len(histories),
        "branch_count": len(histories) * len(candidates),
        "simulator_outer_steps": simulator_outer_steps,
        "maximum_reconstruction_error": maximum_reconstruction_error,
        "maximum_reward_error": maximum_reward_error,
        "gaze_source_mismatch_count": gaze_source_mismatches,
        "gaze_start_mismatch_count": gaze_start_mismatches,
        "numerical_failure_count": numerical_failures,
        "robot_force_limit_count": robot_force_limits,
        "early_end_count": early_ends,
    }
    return result, audit


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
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


def _predict_grid(
    model: RecurrentTwinCritic,
    histories: np.ndarray,
    previous_actions: np.ndarray,
    candidates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first_rows: list[np.ndarray] = []
    second_rows: list[np.ndarray] = []
    with torch.no_grad():
        for history, previous in zip(histories, previous_actions, strict=True):
            repeated_history = torch.from_numpy(
                np.repeat(history[None, :, :], len(candidates), axis=0)
            )
            repeated_previous = torch.from_numpy(
                np.repeat(previous[None, :, :], len(candidates), axis=0)
            )
            action_tensor = torch.from_numpy(candidates)
            first, second = _critic_values(
                model, repeated_history, repeated_previous, action_tensor
            )
            first_rows.append(first.numpy())
            second_rows.append(second.numpy())
    first_values = np.asarray(first_rows, dtype=np.float64)
    second_values = np.asarray(second_rows, dtype=np.float64)
    return first_values, second_values, np.minimum(first_values, second_values)


def _selection_summary(
    predicted: np.ndarray, measured: np.ndarray, residuals: np.ndarray
) -> dict[str, Any]:
    selected = np.argmax(predicted, axis=1)
    shared = int(np.argmax(np.mean(measured, axis=0)))
    oracle = np.max(measured, axis=1)
    selected_returns = measured[np.arange(len(measured)), selected]
    gains = selected_returns - measured[:, shared]
    optimal = np.isclose(measured, oracle[:, None], rtol=0.0, atol=1e-9)
    boundary = np.isin(selected, (0, len(residuals) - 1))
    unsupported = boundary & ~optimal[np.arange(len(measured)), selected]
    boundary_required = np.all(~optimal[:, 1:-1], axis=1) & np.any(
        optimal[:, (0, -1)], axis=1
    )
    correlations = np.asarray(
        [_spearman(row, actual) for row, actual in zip(predicted, measured, strict=True)]
    )
    return {
        "state_count": int(len(measured)),
        "best_shared_action_index": shared,
        "best_shared_delta_k": float(residuals[shared]),
        "mean_selected_gain_over_best_shared": float(np.mean(gains)),
        "median_selected_gain_over_best_shared": float(np.median(gains)),
        "positive_gain_fraction": float(np.mean(gains > 1e-9)),
        "mean_oracle_regret": float(np.mean(oracle - selected_returns)),
        "mean_within_state_spearman": float(np.mean(correlations)),
        "median_within_state_spearman": float(np.median(correlations)),
        "selected_boundary_fraction": float(np.mean(boundary)),
        "unsupported_boundary_fraction": float(np.mean(unsupported)),
        "empirical_boundary_required_fraction": float(np.mean(boundary_required)),
        "selected_action_counts": {
            f"{value:+.2f}": int(np.sum(selected == index))
            for index, value in enumerate(residuals)
        },
        "selected_action_indices": selected.tolist(),
        "selected_gains": gains.tolist(),
        "within_state_spearman": correlations.tolist(),
    }


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"sequential Critic audit already exists: {REPORT}")
    dataset = load_replay_testbench(DATASET)
    arrays = dataset.arrays
    config = V10EnvConfig.from_yaml(CONFIG)
    all_episode_ids = set(int(value) for value in np.unique(arrays["episode_ids"]))
    check_episode_ids = set(CHECK_EPISODES)
    train_episode_ids = all_episode_ids - check_episode_ids
    train_starts = _sample_indices(arrays, train_episode_ids)
    check_starts = _sample_indices(arrays, check_episode_ids)
    macro_gamma = config.reward_discount_gamma ** decision_repeat_steps(config)
    training_samples = _make_samples(arrays, train_starts, macro_gamma)
    model, fit = _fit_critic(training_samples)
    same_state, branch_audit = _collect_same_state_check(arrays, config)

    first, second, predicted = _predict_grid(
        model,
        same_state["histories"],
        same_state["previous_actions"],
        same_state["normalized_grid"],
    )
    reversed_histories = np.concatenate(
        (
            same_state["histories"][:, -2::-1, :],
            same_state["histories"][:, -1:, :],
        ),
        axis=1,
    )
    reversed_previous = np.concatenate(
        (
            same_state["previous_actions"][:, -2::-1, :],
            same_state["previous_actions"][:, -1:, :],
        ),
        axis=1,
    )
    _, _, reversed_predicted = _predict_grid(
        model,
        reversed_histories,
        reversed_previous,
        same_state["normalized_grid"],
    )
    summary = _selection_summary(
        predicted, same_state["measured_returns"], same_state["residual_grid"]
    )
    reversed_summary = _selection_summary(
        reversed_predicted,
        same_state["measured_returns"],
        same_state["residual_grid"],
    )
    selected = np.asarray(summary["selected_action_indices"], dtype=np.int64)
    reversed_selected = np.asarray(
        reversed_summary["selected_action_indices"], dtype=np.int64
    )
    twin_selected_agreement = float(
        np.mean(np.argmax(first, axis=1) == np.argmax(second, axis=1))
    )
    split_profile_counts: dict[str, dict[str, int]] = {}
    for split_name, episode_ids in (
        ("fit", train_episode_ids),
        ("check", check_episode_ids),
    ):
        positions = np.asarray(sorted(episode_ids), dtype=np.int64)
        codes = arrays["episode_behavior_profile_codes"][positions]
        split_profile_counts[split_name] = {
            name: int(np.sum(codes == code))
            for code, name in enumerate(BEHAVIOR_PROFILE_NAMES)
        }
    gates = {
        "dataset_contract_matches": (
            dataset.manifest.get("configuration_revision") == CONFIGURATION_REVISION
            and dataset.manifest.get("observation_contract") == OBSERVATION_CONTRACT_VERSION
            and dataset.manifest.get("action_contract") == ACTION_CONTRACT_VERSION
        ),
        "episode_split_is_disjoint_and_complete": (
            not bool(train_episode_ids & check_episode_ids)
            and train_episode_ids | check_episode_ids == all_episode_ids
            and len(train_episode_ids) == 12
            and len(check_episode_ids) == 6
        ),
        "all_behaviors_represented_in_both_splits": all(
            count > 0 for counts in split_profile_counts.values() for count in counts.values()
        ),
        "training_and_check_samples_present": len(train_starts) > 0 and len(check_starts) > 0,
        "fixed_600_updates_completed": fit["updates"] == TRAINING_UPDATES,
        "fit_numerically_finite": fit["all_losses_finite"] and fit["all_gradients_finite"],
        "check_reconstruction_exact": branch_audit["maximum_reconstruction_error"] <= 1e-7,
        "check_reward_reconstruction_exact": branch_audit["maximum_reward_error"] <= 1e-10,
        "gaze_source_and_start_exact": (
            branch_audit["gaze_source_mismatch_count"] == 0
            and branch_audit["gaze_start_mismatch_count"] == 0
        ),
        "no_branch_early_end": branch_audit["early_end_count"] == 0,
        "no_numerical_failure": branch_audit["numerical_failure_count"] == 0,
        "no_robot_force_limit": branch_audit["robot_force_limit_count"] == 0,
        "positive_mean_action_rank_correlation": summary["mean_within_state_spearman"] > 0.0,
        "positive_mean_selected_gain": summary["mean_selected_gain_over_best_shared"] > 0.0,
        "nonnegative_median_selected_gain": summary["median_selected_gain_over_best_shared"] >= 0.0,
        "unsupported_boundary_not_above_empirical_requirement": (
            summary["unsupported_boundary_fraction"]
            <= summary["empirical_boundary_required_fraction"]
        ),
        "ordered_history_improves_rank": (
            summary["mean_within_state_spearman"]
            > reversed_summary["mean_within_state_spearman"]
        ),
        "history_order_changes_at_least_one_selection": bool(
            np.any(selected != reversed_selected)
        ),
        "actor_and_sac_not_started": True,
        "model_checkpoint_not_retained": True,
    }
    all_gates_passed = all(gates.values())
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "small single-timeline recurrent Critic effect audit",
        "contract": str(CONTRACT.resolve()),
        "dataset": str(DATASET.resolve()),
        "model_seed": MODEL_SEED,
        "history_steps": HISTORY_STEPS,
        "history_seconds": HISTORY_STEPS * 0.5,
        "response_steps": RESPONSE_STEPS,
        "response_seconds": RESPONSE_STEPS * 0.5,
        "fit_episode_ids": sorted(train_episode_ids),
        "check_episode_ids": sorted(check_episode_ids),
        "fit_action_change_sample_count": int(len(train_starts)),
        "check_action_change_sample_count": int(len(check_starts)),
        "behavior_profile_counts": split_profile_counts,
        "fit": fit,
        "same_state_branch_audit": branch_audit,
        "residual_action_grid": same_state["residual_grid"].tolist(),
        "ordered_history": summary,
        "reversed_history_control": reversed_summary,
        "history_order": {
            "mean_spearman_difference": float(
                summary["mean_within_state_spearman"]
                - reversed_summary["mean_within_state_spearman"]
            ),
            "selected_action_change_fraction": float(np.mean(selected != reversed_selected)),
        },
        "twin_critic": {
            "selected_action_agreement_fraction": twin_selected_agreement,
            "mean_absolute_value_difference": float(np.mean(np.abs(first - second))),
        },
        "gates": gates,
        "all_gates_passed": all_gates_passed,
        "decision": (
            "eligible for a separately approved next learner stage"
            if all_gates_passed
            else "stop before Actor or SAC and diagnose the failed Critic gates"
        ),
        "optimizer_steps": TRAINING_UPDATES,
        "critic_training_started": True,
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
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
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
                "report": str(REPORT),
                "all_gates_passed": report["all_gates_passed"],
                "fit_samples": report["fit_action_change_sample_count"],
                "check_states": report["same_state_branch_audit"]["checkpoint_count"],
                "ordered_history": report["ordered_history"],
                "history_order": report["history_order"],
                "failed_gates": [
                    name for name, passed in report["gates"].items() if not passed
                ],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
