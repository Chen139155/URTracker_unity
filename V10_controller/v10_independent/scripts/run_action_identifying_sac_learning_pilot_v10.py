"""Repair replay action identifiability, then repeat the Stage 1B learning pilot."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit_stage1b_critic_effect_v10 import (  # noqa: E402
    CHECKPOINT_DECISIONS,
    EVALUATION_GROUP,
    EVALUATION_SCHEDULER_SEED,
    EVALUATION_SEED_NAMESPACE,
    _evaluate_checkpoint,
    _smoke_scenarios,
    _summarize_architecture,
    _train_smoke_learner,
)
from build_constrained_complete_session_replay_v10 import (  # noqa: E402
    _audit as constrained_audit,
    _smoke_scenarios as collection_smoke_scenarios,
)
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import make_complete_session_env  # noqa: E402
from v10_policy.constrained_session_replay import (  # noqa: E402
    collect_constrained_session_replay,
)
from v10_policy.replay_testbench import (  # noqa: E402
    ReplayScenario,
    ReplayTestbench,
    load_replay_testbench,
)


CONTRACT = ROOT / "docs" / "V10_ACTION_IDENTIFYING_COMPLETE_SESSION_REPLAY_CONTRACT.md"
DATASET = ROOT / "reports" / "E1_ACTION_IDENTIFYING_COMPLETE_SESSION_SMOKE.npz"
CONSTRUCTION_REPORT = (
    ROOT / "reports" / "E1_ACTION_IDENTIFYING_COMPLETE_SESSION_AUDIT.json"
)
LEARNING_REPORT = ROOT / "reports" / "E1_ACTION_IDENTIFYING_SAC_LEARNING_PILOT.json"
GRID_ROWS = 7


def _expand_scenarios(
    base_scenarios: Sequence[ReplayScenario],
) -> tuple[tuple[ReplayScenario, ...], tuple[int, ...], tuple[int, ...]]:
    episodes: list[ReplayScenario] = []
    rows: list[int] = []
    base_ids: list[int] = []
    for scenario in base_scenarios:
        for row in range(GRID_ROWS):
            episodes.append(scenario)
            rows.append(row)
            base_ids.append(scenario.scenario_id)
    return tuple(episodes), tuple(rows), tuple(base_ids)


def _collect(config_path: Path) -> ReplayTestbench:
    base = collection_smoke_scenarios(11, 20260815)
    scenarios, rows, base_ids = _expand_scenarios(base)
    return collect_constrained_session_replay(
        V10EnvConfig.from_yaml(config_path),
        scenarios,
        split_name="action_identifying_training_pool_smoke",
        allowed_gaze_trials=set(range(48)),
        config_path=config_path,
        transition_balanced_grid_rows=rows,
        base_scenario_ids=base_ids,
        additional_provenance_paths=(Path(__file__), CONTRACT),
        include_reward_components=True,
    )


def _index_on_grid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    matches = np.isclose(
        values[..., None], grid.reshape((1,) * values.ndim + (-1,)),
        rtol=0.0,
        atol=1e-6,
    )
    if not np.all(np.sum(matches, axis=-1) == 1):
        raise ValueError("action outside the registered grid")
    return np.argmax(matches, axis=-1)


def _behavior_returns(arrays: dict[str, np.ndarray], gamma: float) -> np.ndarray:
    returns = np.zeros(len(arrays["rewards"]), dtype=np.float64)
    for episode_id in np.unique(arrays["episode_ids"]):
        indices = np.flatnonzero(arrays["episode_ids"] == episode_id)
        indices = indices[np.argsort(arrays["step_indices"][indices])]
        running = 0.0
        for index in indices[::-1]:
            running = float(arrays["rewards"][index]) + gamma * running
            returns[index] = running
    return returns


def _construction_audit(
    dataset: ReplayTestbench,
    config: V10EnvConfig,
) -> dict[str, Any]:
    arrays = dataset.arrays
    action_contract = ActionContract(config.action_profile)
    residual_grid = np.asarray(
        action_contract.calibration_residual_grid, dtype=np.float64
    )
    normalized_grid = np.asarray([
        action_contract.residual_to_normalized([value])[0]
        for value in residual_grid
    ])
    episode_base = arrays["episode_base_scenario_ids"].astype(np.int64)
    episode_rows = arrays["episode_action_schedule_rows"].astype(np.int64)
    episode_ids = arrays["episode_episode_ids"].astype(np.int64)
    base_ids = np.unique(episode_base)
    metadata_names = (
        "episode_scenario_ids",
        "episode_group_ids",
        "episode_seeds",
        "episode_abilities",
        "episode_behavior_profile_codes",
        "episode_low_recruitment_fractions",
        "episode_initial_phases_rad",
        "episode_trajectory_periods_seconds",
        "episode_gaze_source_sequence_indices",
        "episode_gaze_source_start_indices",
    )
    row_failures = 0
    metadata_failures = 0
    initial_failures = 0
    time_failures = 0
    run_grid_failures = 0
    maximum_initial_difference = 0.0
    common_run_counts: list[int] = []
    transition_counts = np.zeros((GRID_ROWS, GRID_ROWS), dtype=np.int64)

    for base_id in base_ids:
        episode_positions = np.flatnonzero(episode_base == base_id)
        if not (
            len(episode_positions) == GRID_ROWS
            and np.array_equal(np.sort(episode_rows[episode_positions]), np.arange(GRID_ROWS))
        ):
            row_failures += 1
        for name in metadata_names:
            values = arrays[name][episode_positions]
            if np.issubdtype(values.dtype, np.floating):
                same = np.allclose(values, values[0], rtol=0.0, atol=1e-7)
            else:
                same = np.all(values == values[0])
            metadata_failures += int(not same)

        transition_groups = [
            np.flatnonzero(arrays["episode_ids"] == episode_ids[position])
            for position in episode_positions
        ]
        initial = np.stack([arrays["observations"][indices[0]] for indices in transition_groups])
        initial_difference = float(np.max(np.abs(initial - initial[0])))
        maximum_initial_difference = max(maximum_initial_difference, initial_difference)
        initial_failures += int(initial_difference > 1e-7)
        reference_steps = arrays["step_indices"][transition_groups[0]]
        reference_times = arrays["time_seconds"][transition_groups[0]]
        for indices in transition_groups[1:]:
            time_failures += int(
                not np.array_equal(arrays["step_indices"][indices], reference_steps)
                or not np.allclose(
                    arrays["time_seconds"][indices], reference_times,
                    rtol=0.0, atol=1e-7,
                )
            )

        run_sets = [
            set(arrays["action_run_ids"][indices].astype(int).tolist())
            for indices in transition_groups
        ]
        common_runs = sorted(set.intersection(*run_sets))
        common_run_counts.append(len(common_runs))
        run_actions: dict[int, np.ndarray] = {}
        for run_id in common_runs:
            values = []
            for indices in transition_groups:
                run_indices = indices[arrays["action_run_ids"][indices] == run_id]
                values.append(float(arrays["commanded_actions"][run_indices[0], 0]))
            run_actions[run_id] = np.asarray(values)
            if not np.allclose(
                np.sort(run_actions[run_id]), np.sort(normalized_grid),
                rtol=0.0, atol=1e-6,
            ):
                run_grid_failures += 1
        for previous_run, current_run in zip(common_runs[:-1], common_runs[1:], strict=True):
            if current_run != previous_run + 1:
                continue
            previous = _index_on_grid(run_actions[previous_run], normalized_grid)
            current = _index_on_grid(run_actions[current_run], normalized_grid)
            for left, right in zip(previous, current, strict=True):
                transition_counts[left, right] += 1

    distinct_successors = [
        int(np.count_nonzero(np.delete(transition_counts[index] > 0, index)))
        for index in range(GRID_ROWS)
    ]
    nonself = transition_counts.copy()
    np.fill_diagonal(nonself, 0)
    nonzero_nonself = nonself[nonself > 0]
    row_entropy = []
    for index in range(GRID_ROWS):
        counts = np.delete(nonself[index].astype(np.float64), index)
        probability = counts / np.sum(counts)
        row_entropy.append(float(-np.sum(probability * np.log(probability)) / np.log(6.0)))

    behavior_return = _behavior_returns(arrays, config.reward_discount_gamma ** 25)
    commanded_indices = _index_on_grid(
        arrays["commanded_actions"][:, 0].astype(np.float64), normalized_grid
    )
    mean_behavior_return = [
        float(np.mean(behavior_return[commanded_indices == index]))
        for index in range(GRID_ROWS)
    ]
    component_error = np.abs(
        arrays["rewards"]
        - arrays["r_tracking"]
        - arrays["r_robot_contribution"]
        - arrays["r_action_smoothness"]
    )
    constrained = constrained_audit(dataset)
    gates = {
        "seven_schedule_rows_per_base": row_failures == 0,
        "matched_scenario_metadata": metadata_failures == 0,
        "identical_initial_observation": initial_failures == 0,
        "matched_time_grid": time_failures == 0,
        "full_grid_at_every_common_run": run_grid_failures == 0,
        "all_42_directed_nonself_transitions_observed": int(np.count_nonzero(nonself)) == 42,
        "six_successors_per_preceding_action": min(distinct_successors) == 6,
        "complete_constrained_sessions": bool(constrained["all_gates_passed"]),
        "reward_components_exact": float(np.max(component_error)) <= 1e-10,
    }
    return {
        "base_scenario_count": int(len(base_ids)),
        "episode_count": int(len(episode_ids)),
        "maximum_initial_observation_difference": maximum_initial_difference,
        "common_run_counts": {
            "minimum": int(np.min(common_run_counts)),
            "median": float(np.median(common_run_counts)),
            "maximum": int(np.max(common_run_counts)),
        },
        "executed_free_change_transition_counts": transition_counts.tolist(),
        "distinct_nonself_successors_per_action": distinct_successors,
        "normalized_successor_entropy_per_action": row_entropy,
        "nonself_transition_count_range": [
            int(np.min(nonzero_nonself)), int(np.max(nonzero_nonself))
        ],
        "mean_behavior_policy_return_by_delta_k": {
            str(float(residual)): value
            for residual, value in zip(residual_grid, mean_behavior_return, strict=True)
        },
        "maximum_reward_decomposition_error": float(np.max(component_error)),
        "constrained_session_audit": constrained,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def _run_complete_policy(
    learner: Any,
    config: V10EnvConfig,
    scenarios: tuple[ReplayScenario, ...],
) -> np.ndarray:
    env = make_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48)),
    )
    returns = []
    try:
        for episode_index in range(len(scenarios)):
            observation, _ = env.reset(
                seed=EVALUATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            previous = np.zeros(1, dtype=np.float32)
            hidden = None
            total = 0.0
            discount = 1.0
            for _ in range(50):
                action, hidden = learner.deterministic_action(observation, previous, hidden)
                observation, reward, terminated, truncated, _ = env.step(action)
                total += discount * float(reward)
                discount *= learner.macro_gamma
                previous = action
                if terminated or truncated:
                    break
            returns.append(total)
    finally:
        env.close()
    return np.asarray(returns, dtype=np.float64)


def _run_complete_fixed(
    normalized_action: np.ndarray,
    config: V10EnvConfig,
    scenarios: tuple[ReplayScenario, ...],
    gamma: float,
) -> np.ndarray:
    env = make_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48)),
    )
    returns = []
    try:
        for episode_index in range(len(scenarios)):
            env.reset(seed=EVALUATION_SCHEDULER_SEED if episode_index == 0 else None)
            total = 0.0
            discount = 1.0
            for _ in range(50):
                _, reward, terminated, truncated, _ = env.step(normalized_action)
                total += discount * float(reward)
                discount *= gamma
                if terminated or truncated:
                    break
            returns.append(total)
    finally:
        env.close()
    return np.asarray(returns, dtype=np.float64)


def _learn_and_evaluate(
    config: V10EnvConfig,
    dataset: ReplayTestbench,
) -> dict[str, Any]:
    learners = {}
    fit = {}
    for architecture in ("feedforward", "recurrent"):
        learners[architecture], fit[architecture] = _train_smoke_learner(
            architecture, config, dataset.arrays
        )

    action_contract = ActionContract(config.action_profile)
    residual_grid = np.asarray(action_contract.calibration_residual_grid, dtype=np.float64)
    candidates = np.asarray([
        action_contract.residual_to_normalized([residual])
        for residual in residual_grid
    ], dtype=np.float32)
    scenarios = _smoke_scenarios(EVALUATION_GROUP, EVALUATION_SEED_NAMESPACE)
    rows = {name: [] for name in learners}
    env = make_complete_session_env(
        config,
        scheduler_seed=EVALUATION_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=set(range(48)),
    )
    zero = np.zeros(1, dtype=np.float32)
    try:
        for episode_index in range(len(scenarios)):
            observation, info = env.reset(
                seed=EVALUATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            observations = [np.asarray(observation, dtype=np.float32)]
            previous_actions = [zero.copy()]
            for decision_index in range(max(CHECKPOINT_DECISIONS) + 1):
                if decision_index in CHECKPOINT_DECISIONS:
                    history_observations = np.asarray(observations, dtype=np.float32)
                    history_actions = np.asarray(previous_actions, dtype=np.float32)
                    for name, learner in learners.items():
                        row, _ = _evaluate_checkpoint(
                            learner,
                            env,
                            history_observations,
                            history_actions,
                            candidates,
                            checkpoint_decision=decision_index,
                        )
                        rows[name].append(row)
                if decision_index == max(CHECKPOINT_DECISIONS):
                    break
                observation, _, terminated, truncated, _ = env.step(zero)
                if terminated or truncated:
                    raise RuntimeError("common history ended before checkpoint")
                observations.append(np.asarray(observation, dtype=np.float32))
                previous_actions.append(zero.copy())
    finally:
        env.close()

    fixed_returns = np.stack([
        _run_complete_fixed(candidate, config, scenarios, learners["feedforward"].macro_gamma)
        for candidate in candidates
    ], axis=1)
    best_fixed_index = int(np.argmax(np.mean(fixed_returns, axis=0)))
    architecture_reports = {}
    for name, learner in learners.items():
        critic = _summarize_architecture(rows[name], residual_grid)
        actor_returns = _run_complete_policy(learner, config, scenarios)
        actor_gains = actor_returns - fixed_returns[:, best_fixed_index]
        architecture_reports[name] = {
            "fit": fit[name],
            "critic": critic,
            "complete_actor": {
                "episode_count": int(len(actor_returns)),
                "mean_return": float(np.mean(actor_returns)),
                "best_fixed_delta_k": float(residual_grid[best_fixed_index]),
                "best_fixed_mean_return": float(np.mean(fixed_returns[:, best_fixed_index])),
                "mean_gain_over_best_fixed": float(np.mean(actor_gains)),
                "median_gain_over_best_fixed": float(np.median(actor_gains)),
                "positive_gain_fraction": float(np.mean(actor_gains > 0.0)),
                "returns": actor_returns.tolist(),
                "gains": actor_gains.tolist(),
            },
        }
    return {
        "fixed_mean_return_by_delta_k": {
            str(float(residual)): float(np.mean(fixed_returns[:, index]))
            for index, residual in enumerate(residual_grid)
        },
        "architectures": architecture_reports,
    }


def run(config_path: Path) -> int:
    if DATASET.exists():
        dataset = load_replay_testbench(DATASET)
        collected_now = False
    else:
        dataset = _collect(config_path)
        dataset.save(DATASET)
        collected_now = True
    config = V10EnvConfig.from_yaml(config_path)
    construction = _construction_audit(dataset, config)
    construction_report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "dataset": str(DATASET.resolve()),
        "collected_now": collected_now,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "construction": construction,
        "all_gates_passed": construction["all_gates_passed"],
    }
    CONSTRUCTION_REPORT.write_text(
        json.dumps(construction_report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    if not construction["all_gates_passed"]:
        print(json.dumps(construction_report, indent=2))
        return 1

    learning = _learn_and_evaluate(config, dataset)
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "dataset": str(DATASET.resolve()),
        "formal_validation_accessed": False,
        "final_test_accessed": False,
        "patient_changed": False,
        "gaze_changed": False,
        "reward_changed": False,
        "observation_changed": False,
        "action_contract_changed": False,
        "learning": learning,
    }
    LEARNING_REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        name: {
            "critic_action_useful": values["critic"]["action_useful"],
            "critic_selected_gain": values["critic"]["metrics"][
                "mean_selected_gain_over_best_shared"
            ],
            "complete_actor_gain": values["complete_actor"][
                "mean_gain_over_best_fixed"
            ],
        }
        for name, values in learning["architectures"].items()
    }
    print(json.dumps({
        "construction_report": str(CONSTRUCTION_REPORT),
        "learning_report": str(LEARNING_REPORT),
        "construction_passed": True,
        "learning_summary": summary,
    }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    args = parser.parse_args()
    return run(args.config.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
