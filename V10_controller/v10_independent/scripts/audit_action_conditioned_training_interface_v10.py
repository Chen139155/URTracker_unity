"""Audit the candidate patient on the existing recurrent complete-session path."""

from __future__ import annotations

import argparse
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

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import PatientResponseBranch
from v10_candidates.action_conditioned_training import (
    ActionConditionedPatientScenarioEnv,
    ActionConditionedScenario,
    action_conditioned_training_scenarios,
    make_action_conditioned_complete_session_env,
)
from v10_candidates.recurrent_sac import (
    EpisodeSequenceReplay,
    RecurrentGaussianActor,
    RecurrentTwinCritic,
)
from v10_env.config import V10EnvConfig
from v10_policy.complete_session import decisions_per_episode


AUDIT_SEED = 2026080617
BURN_IN_STEPS = 4
UNROLL_STEPS = 8
TRAINING_GAZE_TRIALS = set(range(48))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _representative_scenarios() -> tuple[ActionConditionedScenario, ...]:
    return action_conditioned_training_scenarios(
        phases_rad=(0.0,),
        periods_seconds=(8.0,),
    )


def _provenance_rows(
    config: V10EnvConfig,
    scenarios: tuple[ActionConditionedScenario, ...],
) -> list[dict[str, Any]]:
    env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=AUDIT_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=TRAINING_GAZE_TRIALS,
    )
    rows = []
    try:
        for index in range(len(scenarios)):
            observation, info = env.reset(
                seed=AUDIT_SEED if index == 0 else None
            )
            rows.append(
                {
                    "scenario_id": int(info["training_scenario_id"]),
                    "group_id": int(info["training_scenario_group_id"]),
                    "episode_seed": int(info["training_episode_seed"]),
                    "branch": str(info["training_response_branch"]),
                    "ability": float(info["episode_initial_ability"]),
                    "gaze_source": int(
                        info["training_gaze_source_sequence_index"]
                    ),
                    "gaze_start": int(info["training_gaze_source_start_index"]),
                    "observation": np.asarray(observation).tolist(),
                }
            )
    finally:
        env.close()
    return rows


def _commanded_action(decision_index: int) -> np.ndarray:
    pattern = (0.40, -0.40, 0.0, 0.20, -0.20)
    return np.asarray([pattern[decision_index % len(pattern)]], dtype=np.float32)


def _collect_real_replay(
    config: V10EnvConfig,
    scenarios: tuple[ActionConditionedScenario, ...],
) -> tuple[EpisodeSequenceReplay, list[dict[str, Any]]]:
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=AUDIT_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=TRAINING_GAZE_TRIALS,
    )
    episode_steps = decisions_per_episode(config)
    replay = EpisodeSequenceReplay(
        observation_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        burn_in_steps=BURN_IN_STEPS,
        unroll_steps=UNROLL_STEPS,
        expected_episode_steps=episode_steps,
        seed=AUDIT_SEED,
    )
    episode_rows: list[dict[str, Any]] = []
    try:
        for episode_index in range(len(scenarios)):
            observation, reset_info = env.reset(
                seed=AUDIT_SEED if episode_index == 0 else None
            )
            observations = [np.asarray(observation, dtype=np.float32)]
            commanded_actions = []
            executed_actions = []
            rewards = []
            reward_components = []
            terminated_values = []
            truncated_values = []
            robot_force_limit_count = 0
            branch_values = set()
            for decision_index in range(episode_steps):
                action = _commanded_action(decision_index)
                next_observation, reward, terminated, truncated, info = env.step(
                    action
                )
                observations.append(
                    np.asarray(next_observation, dtype=np.float32)
                )
                commanded_actions.append(action)
                executed_actions.append(
                    np.asarray(info["normalized_policy_action"], dtype=np.float32)
                )
                rewards.append(float(reward))
                reward_components.append(
                    [
                        float(info["r_tracking"]),
                        float(info["r_robot_contribution"]),
                        float(info["r_action_smoothness"]),
                    ]
                )
                terminated_values.append(bool(terminated))
                truncated_values.append(bool(truncated))
                robot_force_limit_count += int(bool(info["robot_force_limited"]))
                branch_values.add(str(info["training_response_branch"]))
                if terminated or truncated:
                    break
            arrays = {
                "observations": np.asarray(observations, dtype=np.float32),
                "commanded_actions": np.asarray(
                    commanded_actions, dtype=np.float32
                ),
                "executed_actions": np.asarray(
                    executed_actions, dtype=np.float32
                ),
                "rewards": np.asarray(rewards, dtype=np.float64),
                "reward_components": np.asarray(
                    reward_components, dtype=np.float64
                ),
                "terminated": np.asarray(terminated_values, dtype=bool),
                "truncated": np.asarray(truncated_values, dtype=bool),
            }
            replay.add_episode(
                session_id=f"candidate-session-{episode_index}",
                scenario_group_id=str(
                    reset_info["training_scenario_group_id"]
                ),
                **arrays,
            )
            episode_rows.append(
                {
                    "episode_index": episode_index,
                    "scenario_id": int(reset_info["training_scenario_id"]),
                    "branch": str(reset_info["training_response_branch"]),
                    "ability": float(reset_info["episode_initial_ability"]),
                    "decision_count": len(commanded_actions),
                    "terminated": bool(terminated_values[-1]),
                    "truncated": bool(truncated_values[-1]),
                    "branch_metadata_values": sorted(branch_values),
                    "robot_force_limit_count": robot_force_limit_count,
                    "finite": bool(
                        all(np.all(np.isfinite(value)) for value in arrays.values())
                    ),
                    "return": float(np.sum(rewards)),
                }
            )
    finally:
        env.close()
    return replay, episode_rows


def audit(config_path: Path) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(config_path)
    full_scenarios = action_conditioned_training_scenarios()
    representative = _representative_scenarios()
    first_provenance = _provenance_rows(config, representative)
    second_provenance = _provenance_rows(config, representative)
    provenance_fields = (
        "scenario_id",
        "group_id",
        "episode_seed",
        "branch",
        "ability",
        "gaze_source",
        "gaze_start",
    )
    reproducible = all(
        all(left[field] == right[field] for field in provenance_fields)
        for left, right in zip(first_provenance, second_provenance, strict=True)
    )

    replay, episodes = _collect_real_replay(config, representative)
    batch = replay.sample(batch_size=32)
    tensors = batch.tensors()
    observations = tensors["observations"][:, :-1]
    previous_actions = tensors["previous_actions"][:, :-1]
    actions = tensors["commanded_actions"]
    torch.manual_seed(AUDIT_SEED)
    actor = RecurrentGaussianActor(13, 1)
    critics = RecurrentTwinCritic(13, 1)
    with torch.no_grad():
        actor_actions, _ = actor.deterministic(observations, previous_actions)
        first_q, second_q = critics(observations, previous_actions, actions)

    task_groups: dict[int, list[ActionConditionedScenario]] = {}
    for scenario in full_scenarios:
        task_groups.setdefault(scenario.group_id, []).append(scenario)
    paired_roots = all(
        len(group) == 9
        and len({scenario.seed for scenario in group}) == 1
        and {scenario.ability for scenario in group} == {0.2, 0.5, 0.8}
        and {scenario.response_branch for scenario in group}
        == {branch.value for branch in PatientResponseBranch}
        for group in task_groups.values()
    )
    nonstable_provenance = [
        row
        for row in first_provenance
        if row["branch"] != PatientResponseBranch.STABLE.value
    ]
    paired_nonstable_gaze = len(
        {(row["gaze_source"], row["gaze_start"]) for row in nonstable_provenance}
    ) == 1
    forbidden_tokens = ("ability", "branch", "scenario", "attention")
    raw_keys = set()
    probe_env = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=AUDIT_SEED,
        scenarios=representative[:1],
    )
    try:
        probe_observation, probe_info = probe_env.reset(seed=AUDIT_SEED)
        raw_keys.update(probe_info["raw_observation"])
    finally:
        probe_env.close()

    gates = {
        "current_interface_dimensions": (
            np.asarray(probe_observation).shape == (13,)
            and batch.observations.shape == (32, 13, 13)
            and batch.commanded_actions.shape == (32, 12, 1)
        ),
        "declared_coverage_is_72_complete_cases": (
            len(full_scenarios) == 72 and len(task_groups) == 8
        ),
        "task_groups_pair_all_patient_cases": paired_roots,
        "schedule_and_gaze_provenance_reproducible": reproducible,
        "challenge_and_persistent_gaze_prefix_paired": paired_nonstable_gaze,
        "patient_identity_excluded_from_observation": all(
            token not in key for key in raw_keys for token in forbidden_tokens
        ),
        "nine_real_complete_sessions": (
            replay.episode_count == 9
            and all(row["decision_count"] == 50 for row in episodes)
            and all(not row["terminated"] and row["truncated"] for row in episodes)
        ),
        "one_branch_per_complete_session": all(
            row["branch_metadata_values"] == [row["branch"]] for row in episodes
        ),
        "all_real_values_finite": all(row["finite"] for row in episodes),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in episodes
        ),
        "sequence_windows_stay_inside_episode": bool(
            np.all(np.diff(batch.decision_indices, axis=1) == 1)
            and np.all(batch.decision_indices >= 0)
            and np.all(batch.decision_indices < 50)
        ),
        "previous_command_alignment": bool(
            np.array_equal(
                batch.previous_actions[:, 1:], batch.commanded_actions
            )
        ),
        "burn_in_and_unroll_mask": bool(
            not np.any(batch.loss_mask[:, :BURN_IN_STEPS])
            and np.all(batch.loss_mask[:, BURN_IN_STEPS:])
        ),
        "real_batch_actor_forward": bool(
            actor_actions.shape == (32, 12, 1)
            and torch.isfinite(actor_actions).all()
        ),
        "real_batch_twin_critic_forward": bool(
            first_q.shape == second_q.shape == (32, 12, 1)
            and torch.isfinite(first_q).all()
            and torch.isfinite(second_q).all()
            and not torch.equal(first_q, second_q)
        ),
    }
    module_path = ROOT / "src" / "v10_candidates" / "action_conditioned_training.py"
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "action-conditioned patient complete-session recurrent interface",
        "optimizer_steps": 0,
        "retained_replay": False,
        "retained_model": False,
        "declared_scenario_count": len(full_scenarios),
        "executed_episode_count": len(episodes),
        "executed_physical_step_count": int(
            len(episodes) * config.max_steps
        ),
        "sequence_contract": {
            "decision_interval_seconds": 0.5,
            "decisions_per_episode": 50,
            "burn_in_steps": BURN_IN_STEPS,
            "unroll_steps": UNROLL_STEPS,
        },
        "provenance": first_provenance,
        "episodes": episodes,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "source_hashes": {
            str(config_path.resolve()): _sha256(config_path),
            str(module_path.resolve()): _sha256(module_path),
            str(Path(__file__).resolve()): _sha256(Path(__file__).resolve()),
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT / "reports" / "E1_ACTION_CONDITIONED_TRAINING_INTERFACE_AUDIT.json"
        ),
    )
    args = parser.parse_args()
    report = audit(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "gates": report["gates"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
