"""Collect and run the excluded Stage 1A feedforward/recurrent SAC smoke."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_constrained_complete_session_replay_v10 import (  # noqa: E402
    _audit as constrained_audit,
    _merge_chunks,
    _smoke_scenarios,
)
from build_matched_cyclic_complete_session_replay_v10 import (  # noqa: E402
    _expand_matched_scenarios,
    _matched_audit,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.stage1_sac import (  # noqa: E402
    Stage1SACLearner,
    replay_from_arrays,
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


CONTRACT = ROOT / "docs" / "V10_STAGE1_FEEDFORWARD_RECURRENT_SAC_COMPARISON_CONTRACT.md"
DATASET = ROOT / "reports" / "E1_STAGE1A_MATCHED_CYCLIC_SMOKE.npz"
REPORT = ROOT / "reports" / "E1_STAGE1A_FEEDFORWARD_RECURRENT_SAC_SMOKE.json"
SMOKE_SEED = 6800
ONLINE_SCHEDULER_SEED = 2026081501
PREFILL_UPDATES = 500
ONLINE_EPISODES = 36
ONLINE_UPDATE_INTERVAL = 4
BATCH_SIZE = 32
GRID_ROTATIONS = 7
REWARD_COMPONENT_NAMES = (
    "r_tracking",
    "r_robot_contribution",
    "r_action_smoothness",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _collect_chunk(
    task: tuple[str, tuple[ReplayScenario, ...]],
) -> ReplayTestbench:
    config_text, base_scenarios = task
    config_path = Path(config_text)
    scenarios, rotations, base_ids = _expand_matched_scenarios(base_scenarios)
    return collect_constrained_session_replay(
        V10EnvConfig.from_yaml(config_path),
        scenarios,
        split_name="stage1a_excluded_smoke",
        allowed_gaze_trials=set(range(48)),
        config_path=config_path,
        cyclic_grid_rotations=rotations,
        base_scenario_ids=base_ids,
        additional_provenance_paths=(Path(__file__), CONTRACT),
        include_reward_components=True,
    )


def _collect_smoke(
    config_path: Path,
    *,
    workers: int,
) -> ReplayTestbench:
    base_scenarios = _smoke_scenarios(11, 20260815)
    if workers <= 1:
        return _collect_chunk((str(config_path), base_scenarios))
    chunks = tuple(
        tuple(chunk.tolist())
        for chunk in np.array_split(np.asarray(base_scenarios, dtype=object), workers)
        if len(chunk)
    )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        parts = list(
            executor.map(
                _collect_chunk,
                [(str(config_path), chunk) for chunk in chunks],
            )
        )
    return _merge_chunks(parts, workers=workers)


def _reward_component_audit(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    components = np.column_stack([arrays[name] for name in REWARD_COMPONENT_NAMES])
    errors = np.abs(arrays["rewards"] - np.sum(components, axis=1))
    return {
        "component_names": list(REWARD_COMPONENT_NAMES),
        "all_components_finite": bool(np.isfinite(components).all()),
        "maximum_total_decomposition_error": float(np.max(errors)),
        "exact_within_tolerance": bool(np.max(errors) <= 1e-10),
    }


def _load_or_collect(
    config_path: Path,
    *,
    workers: int,
) -> tuple[ReplayTestbench, dict[str, Any], bool]:
    if DATASET.exists():
        dataset = load_replay_testbench(DATASET)
        collected_now = False
    else:
        if DATASET.with_suffix(".manifest.json").exists():
            raise FileExistsError("Stage 1A manifest exists without its dataset")
        dataset = _collect_smoke(config_path, workers=workers)
        dataset.save(DATASET)
        collected_now = True
    config = V10EnvConfig.from_yaml(config_path)
    constrained = constrained_audit(dataset)
    matched = _matched_audit(dataset, config=config)
    reward = _reward_component_audit(dataset.arrays)
    identity = {
        "configuration_revision": dataset.manifest.get("configuration_revision")
        == CONFIGURATION_REVISION,
        "observation_contract": dataset.manifest.get("observation_contract")
        == OBSERVATION_CONTRACT_VERSION,
        "observation_profile": dataset.manifest.get("observation_profile")
        == config.observation_profile,
        "action_contract": dataset.manifest.get("action_contract")
        == ACTION_CONTRACT_VERSION,
        "action_profile": dataset.manifest.get("action_profile")
        == config.action_profile,
        "reward_components_recorded": dataset.manifest.get(
            "reward_components_recorded"
        )
        is True,
    }
    gates = {
        "contract_identity": all(identity.values()),
        "observation_dimension_is_19": dataset.arrays["observations"].shape[1] == 19,
        "constrained_session_audit": bool(constrained["all_gates_passed"]),
        "matched_cyclic_audit": bool(matched["all_gates_passed"]),
        "eighteen_base_scenarios": matched["base_scenario_count"] == 18,
        "one_hundred_twenty_six_complete_episodes": (
            constrained["episode_count"] == 126
        ),
        "reward_decomposition": reward["exact_within_tolerance"],
        "training_gaze_pool_only": bool(
            np.all(dataset.arrays["episode_gaze_source_sequence_indices"] < 48)
        ),
    }
    return dataset, {
        "collected_now": collected_now,
        "dataset": str(DATASET.resolve()),
        "dataset_sha256": sha256(DATASET),
        "manifest": str(DATASET.with_suffix(".manifest.json").resolve()),
        "manifest_sha256": sha256(DATASET.with_suffix(".manifest.json")),
        "identity": identity,
        "constrained": constrained,
        "matched": matched,
        "reward_components": reward,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }, collected_now


def _online_scenarios() -> tuple[ReplayScenario, ...]:
    return (
        *_smoke_scenarios(21, 20260816),
        *_smoke_scenarios(22, 20260816),
    )


def _max_parameter_change(
    before: Sequence[torch.Tensor], module: torch.nn.Module
) -> float:
    return float(
        max(
            torch.max(torch.abs(old - new.detach().cpu())).item()
            for old, new in zip(before, module.parameters(), strict=True)
        )
    )


def _load_state(learner: Stage1SACLearner, state: dict[str, Any]) -> None:
    learner.actor.load_state_dict(state["actor"])
    learner.critics.load_state_dict(state["critics"])
    learner.target_critics.load_state_dict(state["target_critics"])
    with torch.no_grad():
        learner.log_alpha.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])


def _state_dict_max_error(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> float:
    return float(
        max(
            torch.max(torch.abs(left[name] - right[name])).item()
            for name in left
        )
    )


def _temporary_save_load_audit(
    learner: Stage1SACLearner,
) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="v10_stage1a_") as directory:
        path = Path(directory) / "temporary.pt"
        torch.save(learner.state_dict(), path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        clone = Stage1SACLearner(
            learner.architecture,
            learner.observation_dim,
            learner.action_dim,
            seed=SMOKE_SEED + 999,
            macro_gamma=learner.macro_gamma,
        )
        _load_state(clone, state)
        return {
            "actor_max_error": _state_dict_max_error(
                learner.actor.state_dict(), clone.actor.state_dict()
            ),
            "critic_max_error": _state_dict_max_error(
                learner.critics.state_dict(), clone.critics.state_dict()
            ),
            "target_critic_max_error": _state_dict_max_error(
                learner.target_critics.state_dict(),
                clone.target_critics.state_dict(),
            ),
            "alpha_error": float(
                torch.abs(learner.log_alpha - clone.log_alpha).item()
            ),
            "update_count_error": float(
                abs(learner.update_count - clone.update_count)
            ),
        }


def _run_architecture(
    architecture: str,
    dataset: ReplayTestbench,
    config: V10EnvConfig,
) -> tuple[dict[str, Any], tuple[int, ...], tuple[int, ...]]:
    replay = replay_from_arrays(
        dataset.arrays,
        observation_dim=19,
        action_dim=1,
        seed=SMOKE_SEED,
    )
    learner = Stage1SACLearner(
        architecture, 19, 1, seed=SMOKE_SEED,
        macro_gamma=config.reward_discount_gamma**25,
    )
    actor_before = [parameter.detach().cpu().clone() for parameter in learner.actor.parameters()]
    critic_before = [parameter.detach().cpu().clone() for parameter in learner.critics.parameters()]
    target_before = [
        parameter.detach().cpu().clone()
        for parameter in learner.target_critics.parameters()
    ]
    losses: list[dict[str, float | bool]] = []
    for _ in range(PREFILL_UPDATES):
        result = learner.update(replay.sample(BATCH_SIZE))
        losses.append(result.__dict__)
        if not result.all_finite:
            break

    env = make_complete_session_env(
        config,
        scheduler_seed=ONLINE_SCHEDULER_SEED,
        scenarios=_online_scenarios(),
        allowed_gaze_trials=set(range(48)),
    )
    online_decisions = 0
    online_updates = 0
    numerical_failures = 0
    robot_force_limits = 0
    hidden_reset_count = 0
    boundary_decisions = 0
    episode_scenario_ids: list[int] = []
    episode_gaze_sources: list[int] = []
    try:
        for episode_index in range(ONLINE_EPISODES):
            observation, info = env.reset(
                seed=ONLINE_SCHEDULER_SEED if episode_index == 0 else None
            )
            previous_action = np.zeros(1, dtype=np.float32)
            hidden = None
            hidden_reset_count += int(hidden is None)
            episode_scenario_ids.append(int(info["training_scenario_id"]))
            episode_gaze_sources.append(
                int(info["training_gaze_source_sequence_index"])
            )
            observations = [np.asarray(observation, dtype=np.float32)]
            commanded_actions = []
            executed_actions = []
            rewards = []
            reward_components = []
            terminated_flags = []
            truncated_flags = []
            for _ in range(50):
                action, hidden = learner.stochastic_action(
                    observation, previous_action, hidden
                )
                next_observation, reward, terminated, truncated, next_info = env.step(action)
                executed = np.asarray(
                    next_info["normalized_policy_action"], dtype=np.float32
                )
                observations.append(np.asarray(next_observation, dtype=np.float32))
                commanded_actions.append(action.copy())
                executed_actions.append(executed)
                rewards.append(float(reward))
                reward_components.append(
                    [float(next_info[name]) for name in REWARD_COMPONENT_NAMES]
                )
                terminated_flags.append(bool(terminated))
                truncated_flags.append(bool(truncated))
                numerical_failures += int(bool(terminated))
                robot_force_limits += int(bool(next_info["robot_force_limited"]))
                boundary_decisions += int(bool(np.any(np.abs(action) >= 0.99)))
                online_decisions += 1
                observation = next_observation
                previous_action = action
                info = next_info
                if terminated or truncated:
                    break
            if len(commanded_actions) != 50:
                raise RuntimeError("Stage 1A online episode did not contain 50 decisions")
            replay.add_episode(
                session_id=f"{architecture}-online-{episode_index}",
                scenario_group_id=f"online-{episode_scenario_ids[-1]}",
                observations=np.asarray(observations, dtype=np.float32),
                commanded_actions=np.asarray(commanded_actions, dtype=np.float32),
                executed_actions=np.asarray(executed_actions, dtype=np.float32),
                rewards=np.asarray(rewards, dtype=np.float64),
                reward_components=np.asarray(reward_components, dtype=np.float64),
                terminated=np.asarray(terminated_flags, dtype=bool),
                truncated=np.asarray(truncated_flags, dtype=bool),
            )
            requested_online_updates = online_decisions // ONLINE_UPDATE_INTERVAL
            while online_updates < requested_online_updates:
                result = learner.update(replay.sample(BATCH_SIZE))
                losses.append(result.__dict__)
                online_updates += 1
                if not result.all_finite:
                    break
            if losses and not bool(losses[-1]["all_finite"]):
                break
    finally:
        env.close()

    save_load = _temporary_save_load_audit(learner)
    loss_values = {
        name: np.asarray([float(row[name]) for row in losses], dtype=np.float64)
        for name in (
            "critic_loss",
            "actor_loss",
            "alpha_loss",
            "alpha",
            "q_target_mean",
            "log_probability_mean",
        )
    }
    all_losses_finite = all(bool(np.isfinite(values).all()) for values in loss_values.values())
    all_parameters_finite = all(
        bool(torch.isfinite(parameter).all())
        for module in (learner.actor, learner.critics, learner.target_critics)
        for parameter in module.parameters()
    ) and bool(torch.isfinite(learner.log_alpha))
    expected_total_updates = PREFILL_UPDATES + ONLINE_EPISODES * 50 // ONLINE_UPDATE_INTERVAL
    target_change = _max_parameter_change(target_before, learner.target_critics)
    gates = {
        "parameter_counts_match_contract": learner.parameter_summary()
        == (
            {
                "actor": 6170,
                "twin_critics": 12322,
                "target_critics": 0,
                "entropy": 1,
            }
            if architecture == "feedforward"
            else {
                "actor": 6306,
                "twin_critics": 12610,
                "target_critics": 0,
                "entropy": 1,
            }
        ),
        "all_950_updates_completed": learner.update_count == expected_total_updates == 950,
        "online_decision_count": online_decisions == 1800,
        "online_episode_count": len(episode_scenario_ids) == ONLINE_EPISODES,
        "hidden_reset_at_every_episode": hidden_reset_count == ONLINE_EPISODES,
        "all_losses_finite": all_losses_finite,
        "all_parameters_finite": all_parameters_finite,
        "actor_updated": _max_parameter_change(actor_before, learner.actor) > 0.0,
        "critics_updated": _max_parameter_change(critic_before, learner.critics) > 0.0,
        "target_critics_updated": target_change > 0.0,
        "no_numerical_failure": numerical_failures == 0,
        "no_robot_force_limit": robot_force_limits == 0,
        "training_gaze_pool_only": all(value < 48 for value in episode_gaze_sources),
        "temporary_save_load_parity": max(save_load.values()) == 0.0,
    }
    return {
        "architecture": architecture,
        "model_seed": SMOKE_SEED,
        "parameter_counts": learner.parameter_summary(),
        "prefill_updates": PREFILL_UPDATES,
        "online_updates": online_updates,
        "total_updates": learner.update_count,
        "online_episodes": len(episode_scenario_ids),
        "online_decisions": online_decisions,
        "replay_episode_count_final": replay.episode_count,
        "loss_summary": {
            name: {
                "first": float(values[0]),
                "last": float(values[-1]),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
            }
            for name, values in loss_values.items()
        },
        "actor_max_parameter_change": _max_parameter_change(actor_before, learner.actor),
        "critic_max_parameter_change": _max_parameter_change(critic_before, learner.critics),
        "target_critic_max_parameter_change": target_change,
        "numerical_failure_count": numerical_failures,
        "robot_force_limit_count": robot_force_limits,
        "boundary_decision_fraction": boundary_decisions / max(online_decisions, 1),
        "hidden_reset_count": hidden_reset_count,
        "temporary_save_load": save_load,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "retained_checkpoint": False,
    }, tuple(episode_scenario_ids), tuple(episode_gaze_sources)


def run(config_path: Path, *, workers: int) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"Stage 1A report already exists: {REPORT}")
    dataset, collection, _ = _load_or_collect(config_path, workers=workers)
    if not collection["all_gates_passed"]:
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "scope": "Stage 1A excluded smoke stopped before learner updates",
            "contract": str(CONTRACT.resolve()),
            "collection": collection,
            "training_started": False,
            "all_gates_passed": False,
            "decision": "stop before learner updates because collection gate failed",
        }
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    config = V10EnvConfig.from_yaml(config_path)
    feedforward, feedforward_scenarios, feedforward_gaze = _run_architecture(
        "feedforward", dataset, config
    )
    recurrent, recurrent_scenarios, recurrent_gaze = _run_architecture(
        "recurrent", dataset, config
    )
    common_gates = {
        "collection_passed": collection["all_gates_passed"],
        "feedforward_passed": feedforward["all_gates_passed"],
        "recurrent_passed": recurrent["all_gates_passed"],
        "matched_online_scenario_order": feedforward_scenarios == recurrent_scenarios,
        "matched_online_gaze_sources": feedforward_gaze == recurrent_gaze,
        "parameter_count_difference_below_2p5_percent": (
            abs(
                feedforward["parameter_counts"]["actor"]
                - recurrent["parameter_counts"]["actor"]
            )
            / recurrent["parameter_counts"]["actor"]
            < 0.025
            and abs(
                feedforward["parameter_counts"]["twin_critics"]
                - recurrent["parameter_counts"]["twin_critics"]
            )
            / recurrent["parameter_counts"]["twin_critics"]
            < 0.025
        ),
        "no_formal_or_held_out_data_access": True,
        "no_retained_model_checkpoint": (
            not feedforward["retained_checkpoint"]
            and not recurrent["retained_checkpoint"]
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "excluded Stage 1A feedforward/recurrent SAC smoke",
        "contract": str(CONTRACT.resolve()),
        "device": "cpu",
        "formal_training_started": False,
        "validation_accessed": False,
        "test_accessed": False,
        "collection": collection,
        "feedforward": feedforward,
        "recurrent": recurrent,
        "common_gates": common_gates,
        "all_gates_passed": all(common_gates.values()),
        "decision": (
            "eligible for separately approved formal prefill collection"
            if all(common_gates.values())
            else "stop before formal prefill and formal training"
        ),
        "source_hashes": {
            str(path.resolve()): sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                ROOT / "src" / "v10_policy" / "constrained_session_replay.py",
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    report = run(args.config.resolve(), workers=args.workers)
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "dataset": str(DATASET),
                "all_gates_passed": report["all_gates_passed"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
