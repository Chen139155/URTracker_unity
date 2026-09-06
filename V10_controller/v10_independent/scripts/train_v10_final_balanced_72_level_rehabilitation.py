"""Train and validate the approved final balanced V10 rehabilitation policy."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_continuous_ability_axis_heldout_generalization_v10 as ability_eval  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_nine_patient_shared_policy_pilot_v10 as previous  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    ActionConditionedScenario,
    action_conditioned_training_scenarios,
)
from v10_candidates.continuous_task_first import MeasuredTaskModeSupervisor  # noqa: E402
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousTaskFirstBatch,
    ContinuousTaskFirstSAC,
    EqualCellContinuousReplay,
    qualified_block_therapeutic_reward,
)
from v10_candidates.cost_bearing_replay import TrackingCostActionRepeatWrapper  # noqa: E402
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_env.approved_simulation import approved_simulation_config  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.controllers import RuleAANController  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_FINAL_BALANCED_72_LEVEL_REHABILITATION_TRAINING_CONTRACT.md"
OUTPUT = ROOT / "reports" / "E2_V10_FINAL_BALANCED_72_LEVEL_REHABILITATION"
REPORT = OUTPUT / "report.json"
MANIFEST = OUTPUT / "manifest.json"
INVENTORY = OUTPUT / "inventory.json"
CHECKPOINT = OUTPUT / "final_policy.checkpoint.pt"
RESUME_STATE = OUTPUT / "resume_state.pt"
PROGRESS = OUTPUT / "progress.json"

ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = tuple(branch.value for branch in previous.BRANCHES)
TRAIN_PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
TRAIN_PERIODS = (8.0, 11.0)
VALIDATION_PHASES = (math.pi / 4.0, 5.0 * math.pi / 4.0)
TEST_PHASES = (3.0 * math.pi / 4.0, 7.0 * math.pi / 4.0)
VALIDATION_PERIOD = 9.5
TEST_PERIOD = 10.0
TRAIN_GAZE = frozenset(range(36))
VALIDATION_STABLE_GAZE = frozenset({44})
VALIDATION_LAPSE_GAZE = frozenset({49})
TEST_GAZE = frozenset({60})

TRAIN_SEED = 2026081111
EXPLORATION_SEED = 2026081112
SCHEDULER_SEED = 2026081113
SCENARIO_SEED = 2026081114
VALIDATION_SEED = 2026081115
TEST_SEED = 2026081116
LONG_SEED = 2026081117
HISTORY_STEPS = 8
TOLERANCE_M = 0.020
EPOCHS = 12
LEVEL_COUNT = 72
EPISODES_PER_EPOCH = 72
DECISIONS_PER_EPISODE = 50
UPDATES_PER_EPOCH = 2304
EXPECTED_UPDATES = EPOCHS * UPDATES_PER_EPOCH
REPLAY_CAPACITY = 65_536


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _seed(*values: int) -> int:
    return int(
        np.random.SeedSequence(values).generate_state(1, dtype=np.uint32)[0]
    )


def patient_key(ability: float, branch: str) -> str:
    return f"ability={ability:.2f}|branch={branch}"


def level_key(scenario: ActionConditionedScenario) -> str:
    return (
        f"{patient_key(scenario.ability, scenario.response_branch)}"
        f"|phase={scenario.initial_phase_rad:.12f}"
        f"|period={scenario.trajectory_period_seconds:.2f}"
    )


def declared_training_scenarios(epoch_index: int = 0) -> tuple[ActionConditionedScenario, ...]:
    namespace = _seed(SCENARIO_SEED, epoch_index)
    return action_conditioned_training_scenarios(
        abilities=ABILITIES,
        response_branches=BRANCHES,
        phases_rad=TRAIN_PHASES,
        periods_seconds=TRAIN_PERIODS,
        initial_tracking_error_m=previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=namespace,
    )


def ordered_training_scenarios(epoch_index: int) -> tuple[ActionConditionedScenario, ...]:
    scenarios = declared_training_scenarios(epoch_index)
    rng = np.random.default_rng(_seed(SCHEDULER_SEED, epoch_index))
    return tuple(scenarios[int(index)] for index in rng.permutation(len(scenarios)))


def persistent_exploration_targets(episode_index: int) -> np.ndarray:
    rng = np.random.default_rng(_seed(EXPLORATION_SEED, episode_index))
    chunk_values = rng.uniform(-1.0, 1.0, size=math.ceil(DECISIONS_PER_EPISODE / 4))
    return np.repeat(chunk_values, 4)[:DECISIONS_PER_EPISODE].astype(np.float64)


def _evaluation_scenarios(
    *, phases: Sequence[float], period: float, seed_namespace: int
) -> tuple[ActionConditionedScenario, ...]:
    return action_conditioned_training_scenarios(
        abilities=ABILITIES,
        response_branches=BRANCHES,
        phases_rad=phases,
        periods_seconds=(period,),
        initial_tracking_error_m=previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=seed_namespace,
    )


def _single_scenario_env(
    config: Any,
    scenario: ActionConditionedScenario,
    *,
    scheduler_seed: int,
    allowed_gaze_trials: Iterable[int],
    record: bool,
) -> TrackingCostActionRepeatWrapper:
    wrapped = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=scheduler_seed,
        scenarios=(scenario,),
        allowed_gaze_trials=set(int(value) for value in allowed_gaze_trials),
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        wrapped,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision, repeat_steps
        ),
        record_paper_physical_trace=record,
    )


class LevelBalancedReplay(EqualCellContinuousReplay):
    """Equal-level replay with shuffled no-replacement cycles per level."""

    def __init__(self, observation_dim: int, level_keys: Sequence[str]) -> None:
        super().__init__(
            observation_dim,
            HISTORY_STEPS,
            level_keys,
            capacity=REPLAY_CAPACITY,
            seed=TRAIN_SEED,
        )
        self.active_level: str | None = None
        self._sample_cycles: dict[str, list[int]] = {key: [] for key in level_keys}

    def add(self, **kwargs: Any) -> None:
        if self.active_level is None:
            raise RuntimeError("active replay level must be set before collection")
        kwargs["cell_key"] = self.active_level
        super().add(**kwargs)

    def reset_sample_cycles(self) -> None:
        for key in self.declared_cells:
            self._sample_cycles[key] = []

    def _next_index(self, key: str) -> int:
        cycle = self._sample_cycles[key]
        if not cycle:
            eligible = np.flatnonzero(self.cell_keys[: self._size] == key)
            if not len(eligible):
                raise ValueError(f"replay level has no transitions: {key}")
            cycle.extend(int(value) for value in eligible[self._rng.permutation(len(eligible))])
        return cycle.pop()

    def sample_equal(self, per_cell: int = 1) -> ContinuousTaskFirstBatch:
        if per_cell != 1:
            raise ValueError("final 72-level replay draws exactly one history per level")
        chosen = np.asarray(
            [self._next_index(key) for key in self.declared_cells], dtype=np.int64
        )
        order = self._rng.permutation(len(chosen))
        indices = chosen[order]
        keys = tuple(self.declared_cells[int(value)] for value in order)
        return ContinuousTaskFirstBatch(
            observations=self.observations[indices].copy(),
            previous_actions=self.previous_actions[indices].copy(),
            valid=self.valid[indices].copy(),
            actions=self.actions[indices].copy(),
            current_applied_actions=self.current_applied_actions[indices].copy(),
            next_observations=self.next_observations[indices].copy(),
            next_previous_actions=self.next_previous_actions[indices].copy(),
            next_valid=self.next_valid[indices].copy(),
            next_applied_actions=self.next_applied_actions[indices].copy(),
            tracking_signed_margins=self.tracking_signed_margins[indices].copy(),
            therapeutic_rewards=self.therapeutic_rewards[indices].copy(),
            modes=self.modes[indices].copy(),
            next_modes=self.next_modes[indices].copy(),
            terminated=self.terminated[indices].copy(),
            cell_keys=keys,
        )

    def serializable_state(self) -> dict[str, Any]:
        names = (
            "observations", "previous_actions", "valid", "actions",
            "current_applied_actions", "next_observations",
            "next_previous_actions", "next_valid", "next_applied_actions",
            "tracking_signed_margins", "therapeutic_rewards", "modes",
            "next_modes", "terminated", "cell_keys",
        )
        return {
            "cursor": self._cursor,
            "size": self._size,
            "rng_state": self._rng.bit_generator.state,
            "sample_cycles": copy.deepcopy(self._sample_cycles),
            "arrays": {name: getattr(self, name)[: self._size].copy() for name in names},
        }

    def load_serializable_state(self, state: dict[str, Any]) -> None:
        self._cursor = int(state["cursor"])
        self._size = int(state["size"])
        self._rng.bit_generator.state = state["rng_state"]
        self._sample_cycles = {
            str(key): [int(value) for value in values]
            for key, values in state["sample_cycles"].items()
        }
        for name, values in state["arrays"].items():
            getattr(self, name)[: self._size] = values


def _configure_recorder_paths(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)


def _new_learner(config: Any, observation_dim: int) -> ContinuousTaskFirstSAC:
    return ContinuousTaskFirstSAC(
        observation_dim,
        action_contract=ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping),
        seed=TRAIN_SEED,
        gamma=0.95,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
    )


def _load_learner_state(learner: ContinuousTaskFirstSAC, state: dict[str, Any]) -> None:
    learner.actor.load_state_dict(state["actor"])
    learner.tracking_critics.load_state_dict(state["tracking_critics"])
    learner.therapeutic_critics.load_state_dict(state["therapeutic_critics"])
    learner.target_tracking_critics.load_state_dict(state["target_tracking_critics"])
    learner.target_therapeutic_critics.load_state_dict(state["target_therapeutic_critics"])
    with torch.no_grad():
        learner.log_alpha.copy_(state["log_alpha"])
    learner.actor_optimizer.load_state_dict(state["actor_optimizer"])
    learner.tracking_optimizer.load_state_dict(state["tracking_optimizer"])
    learner.therapeutic_optimizer.load_state_dict(state["therapeutic_optimizer"])
    learner.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
    learner.update_count = int(state["update_count"])


def preflight() -> dict[str, Any]:
    scenarios = declared_training_scenarios(0)
    levels = tuple(level_key(value) for value in scenarios)
    patient_counts = Counter(patient_key(value.ability, value.response_branch) for value in scenarios)
    group_counts = Counter(value.group_id for value in scenarios)
    exploration = persistent_exploration_targets(0)
    gates = {
        "exact_nine_patient_combinations": len(patient_counts) == 9,
        "exact_seventy_two_unique_levels": len(scenarios) == LEVEL_COUNT
        and len(set(levels)) == LEVEL_COUNT,
        "each_patient_has_eight_task_contexts": set(patient_counts.values()) == {8},
        "eight_task_groups_each_have_nine_patients": len(group_counts) == 8
        and set(group_counts.values()) == {9},
        "four_phases_and_two_periods_covered": {
            round(value.initial_phase_rad, 12) for value in scenarios
        } == {round(value, 12) for value in TRAIN_PHASES}
        and {value.trajectory_period_seconds for value in scenarios} == set(TRAIN_PERIODS),
        "persistent_exploration_has_fifty_finite_bounded_targets": exploration.shape == (50,)
        and np.isfinite(exploration).all()
        and np.max(np.abs(exploration)) <= 1.0,
        "persistent_exploration_holds_four_decisions": all(
            np.allclose(exploration[start : min(start + 4, 50)], exploration[start])
            for start in range(0, 50, 4)
        ),
        "budget_arithmetic_exact": EPOCHS * LEVEL_COUNT == 864
        and EPOCHS * LEVEL_COUNT * 50 == 43_200
        and EPOCHS * LEVEL_COUNT * 1250 == 1_080_000
        and EPOCHS * UPDATES_PER_EPOCH == 27_648,
        "source_partitions_disjoint": TRAIN_GAZE.isdisjoint(
            VALIDATION_STABLE_GAZE | VALIDATION_LAPSE_GAZE | TEST_GAZE
        )
        and (VALIDATION_STABLE_GAZE | VALIDATION_LAPSE_GAZE).isdisjoint(TEST_GAZE),
    }
    return {
        "gates": gates,
        "all_passed": all(gates.values()),
        "patient_counts": dict(patient_counts),
        "task_group_counts": {str(key): value for key, value in group_counts.items()},
        "level_keys": levels,
    }


def _save_resume(
    *, epoch_completed: int, learner: ContinuousTaskFirstSAC,
    replay: LevelBalancedReplay, epoch_summaries: list[dict[str, Any]],
) -> None:
    state = {
        "epoch_completed": epoch_completed,
        "learner": learner.state_dict(),
        "replay": replay.serializable_state(),
        "torch_rng_state": torch.get_rng_state(),
        "epoch_summaries": epoch_summaries,
    }
    temporary = RESUME_STATE.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(RESUME_STATE)
    _write_json(
        PROGRESS,
        {
            "epoch_completed": epoch_completed,
            "joint_update_count": learner.update_count,
            "replay_size": len(replay),
            "epoch_summaries": epoch_summaries,
        },
    )


def _train(config: Any) -> tuple[ContinuousTaskFirstSAC, dict[str, Any]]:
    probe_scenario = declared_training_scenarios(0)[0]
    probe = _single_scenario_env(
        config, probe_scenario, scheduler_seed=SCHEDULER_SEED,
        allowed_gaze_trials=TRAIN_GAZE, record=False,
    )
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    levels = tuple(level_key(value) for value in declared_training_scenarios(0))
    learner = _new_learner(config, observation_dim)
    replay = LevelBalancedReplay(observation_dim, levels)
    epoch_summaries: list[dict[str, Any]] = []
    start_epoch = 0
    if RESUME_STATE.exists():
        state = torch.load(RESUME_STATE, map_location="cpu", weights_only=False)
        _load_learner_state(learner, state["learner"])
        replay.load_serializable_state(state["replay"])
        torch.set_rng_state(state["torch_rng_state"])
        epoch_summaries = list(state["epoch_summaries"])
        start_epoch = int(state["epoch_completed"]) + 1

    for epoch_index in range(start_epoch, EPOCHS):
        shard = OUTPUT / "training_shards" / f"epoch_{epoch_index + 1:02d}"
        _configure_recorder_paths(shard)
        recorder = mechanism.RunRecorder(root=shard)
        episodes: list[dict[str, Any]] = []
        update_rows: list[dict[str, Any]] = []
        try:
            for local_index, scenario in enumerate(ordered_training_scenarios(epoch_index)):
                global_episode = epoch_index * LEVEL_COUNT + local_index
                active_level = level_key(scenario)
                replay.active_level = active_level
                env_seed = _seed(SCHEDULER_SEED, epoch_index, local_index)
                env = _single_scenario_env(
                    config, scenario, scheduler_seed=env_seed,
                    allowed_gaze_trials=TRAIN_GAZE, record=True,
                )
                try:
                    episode = mechanism._run_episode(
                        env=env,
                        config=config,
                        learner=learner,
                        replay=replay,
                        recorder=recorder,
                        episode_index=global_episode,
                        split=f"training_epoch_{epoch_index + 1:02d}",
                        exploration_targets=(
                            persistent_exploration_targets(global_episode)
                            if epoch_index == 0 else None
                        ),
                        deterministic=False,
                        reset_seed=env_seed,
                    )
                finally:
                    env.close()
                episode["level_key"] = active_level
                recorder.episodes[-1]["level_key"] = active_level
                episodes.append(episode)

            replay.reset_sample_cycles()
            sampled = Counter()
            for _ in range(UPDATES_PER_EPOCH):
                batch = replay.sample_equal(1)
                sampled.update(batch.cell_keys)
                update = learner.update(batch)
                row = {
                    "update_index": learner.update_count,
                    "after_epoch_index": epoch_index,
                    **asdict(update),
                }
                recorder.training.append(row)
                update_rows.append(row)
                if not update.all_finite:
                    raise RuntimeError("final learner update became non-finite")
        finally:
            recorder.close()

        counts = Counter(row["level_key"] for row in episodes)
        summary = {
            "epoch_index": epoch_index,
            "episode_count": len(episodes),
            "decision_count": sum(row["decision_count"] for row in episodes),
            "physical_sample_count": sum(row["physical_step_count"] for row in episodes),
            "joint_update_count_after_epoch": learner.update_count,
            "level_episode_counts": dict(counts),
            "level_sample_counts": dict(sampled),
            "gaze_sources": sorted(
                {int(row["gaze_source_sequence_index"]) for row in episodes}
            ),
            "all_complete_finite": all(
                row["completed_by_time_limit"] and row["finite"]
                and not row["numerical_failure"] for row in episodes
            ),
            "robot_force_limit_count": sum(
                int(row["robot_force_limit_count"]) for row in episodes
            ),
            "final_update": update_rows[-1],
            "shard": str(shard.resolve()),
        }
        epoch_summaries.append(summary)
        _save_resume(
            epoch_completed=epoch_index,
            learner=learner,
            replay=replay,
            epoch_summaries=epoch_summaries,
        )

    gates = {
        "twelve_epochs_complete": len(epoch_summaries) == EPOCHS,
        "all_epochs_have_seventy_two_complete_levels": all(
            row["episode_count"] == LEVEL_COUNT
            and len(row["level_episode_counts"]) == LEVEL_COUNT
            and set(row["level_episode_counts"].values()) == {1}
            and row["all_complete_finite"] for row in epoch_summaries
        ),
        "all_updates_sample_every_level_once": all(
            len(row["level_sample_counts"]) == LEVEL_COUNT
            and set(row["level_sample_counts"].values()) == {UPDATES_PER_EPOCH}
            for row in epoch_summaries
        ),
        "exact_joint_updates": learner.update_count == EXPECTED_UPDATES,
        "exact_replay_size": len(replay) == EPOCHS * LEVEL_COUNT * 50,
        "no_training_force_limit": all(
            row["robot_force_limit_count"] == 0 for row in epoch_summaries
        ),
    }
    return learner, {
        "integrity_gates": gates,
        "all_integrity_gates_passed": all(gates.values()),
        "episode_count": EPOCHS * LEVEL_COUNT,
        "decision_count": EPOCHS * LEVEL_COUNT * 50,
        "physical_sample_count": EPOCHS * LEVEL_COUNT * 1250,
        "joint_update_count": learner.update_count,
        "replay_size": len(replay),
        "epoch_summaries": epoch_summaries,
    }


def _eval_gaze(branch: str, split: str) -> frozenset[int]:
    if split == "validation":
        return VALIDATION_STABLE_GAZE if branch == "stable" else VALIDATION_LAPSE_GAZE
    return TEST_GAZE


def _evaluate_policy(
    config: Any, learner: ContinuousTaskFirstSAC, *, split: str,
    scenarios: Sequence[ActionConditionedScenario], seed_base: int,
) -> tuple[list[dict[str, Any]], Path]:
    shard = OUTPUT / "evaluation_shards" / f"{split}_policy"
    _configure_recorder_paths(shard)
    recorder = mechanism.RunRecorder(root=shard)
    episodes = []
    try:
        for index, scenario in enumerate(scenarios):
            env_seed = _seed(seed_base, index)
            env = _single_scenario_env(
                config, scenario, scheduler_seed=env_seed,
                allowed_gaze_trials=_eval_gaze(scenario.response_branch, split),
                record=True,
            )
            try:
                episode = mechanism._run_episode(
                    env=env, config=config, learner=learner, replay=None,
                    recorder=recorder, episode_index=index,
                    split=f"{split}_policy", exploration_targets=None,
                    deterministic=True, reset_seed=env_seed,
                )
            finally:
                env.close()
            episodes.append(episode)
    finally:
        recorder.close()
    return episodes, shard


def _evaluate_reference(
    config: Any, *, split: str, name: str,
    scenarios: Sequence[ActionConditionedScenario], seed_base: int,
) -> tuple[list[dict[str, Any]], Path]:
    if name not in {"fixed_k30", "rule_aan"}:
        raise ValueError("unknown reference controller")
    shard = OUTPUT / "evaluation_shards" / f"{split}_{name}"
    _configure_recorder_paths(shard)
    recorder = mechanism.RunRecorder(root=shard)
    contract = ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping)
    fixed = float(contract.residual_to_normalized([0.0])[0])
    episodes = []
    try:
        for index, scenario in enumerate(scenarios):
            env_seed = _seed(seed_base, index)
            env = _single_scenario_env(
                config, scenario, scheduler_seed=env_seed,
                allowed_gaze_trials=_eval_gaze(scenario.response_branch, split),
                record=True,
            )
            rule = RuleAANController(contract) if name == "rule_aan" else None
            try:
                observation, reset_info = env.reset(seed=env_seed)
                initial_info = dict(reset_info)
                info_for_controller = dict(reset_info)
                if rule is not None:
                    rule.reset()
                supervisor = MeasuredTaskModeSupervisor(TOLERANCE_M)
                previous_residual = 0.0
                trace = []
                terminated = truncated = False
                for decision_index in range(decisions_per_episode(config)):
                    start_observation = np.asarray(observation, dtype=np.float64).copy()
                    mode = supervisor.mode
                    if rule is None:
                        requested = fixed
                        selection = "fixed_k30"
                    else:
                        requested = float(
                            np.asarray(rule.predict(observation, info_for_controller)).reshape(-1)[0]
                        )
                        selection = "existing_rule_aan_continuous"
                    next_observation, _, terminated, truncated, info = env.step(
                        np.asarray([requested], dtype=np.float32)
                    )
                    block_median = float(np.median(info["macro_tracking_errors_m"]))
                    next_mode = supervisor.observe_completed_block(block_median).current_mode
                    executed = float(np.asarray(info["policy_action"])[0])
                    reward, components = qualified_block_therapeutic_reward(
                        block_median_error_m=block_median,
                        patient_support_impulse_n_s=float(
                            info["macro_patient_active_task_support_impulse_n_s"]
                        ),
                        robot_support_impulse_n_s=float(
                            info["macro_robot_task_support_impulse_n_s"]
                        ),
                        executed_residual=executed,
                        previous_executed_residual=previous_residual,
                    )
                    row = mechanism._continuous_trace_row(
                        config=config, decision_index=decision_index,
                        start_observation=start_observation,
                        next_observation=next_observation,
                        requested_normalized=requested,
                        therapeutic_reward=reward,
                        reward_components=components,
                        info=info, mode=mode, next_mode=next_mode,
                        selection_mode=selection, policy_decision=None,
                    )
                    cell = patient_key(scenario.ability, scenario.response_branch)
                    trace.append(
                        recorder.append_decision(
                            row, split=f"{split}_{name}", episode_index=index,
                            cell_key=cell,
                        )
                    )
                    observation = next_observation
                    info_for_controller = info
                    previous_residual = executed
                    if terminated or truncated:
                        break
                episode = mechanism._episode_summary(
                    episode_index=index, reset_info=initial_info, trace=trace,
                    terminated=terminated, truncated=truncated,
                )
                recorder.episodes.append(
                    {"split": f"{split}_{name}", **mechanism._compact_episode(episode)}
                )
                episodes.append(episode)
            finally:
                env.close()
    finally:
        recorder.close()
    return episodes, shard


def _aggregate_by_patient(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    aggregate = ability_eval._aggregate_outcomes(list(episodes))
    rows = aggregate["episodes"]
    by_patient = {}
    for ability in ABILITIES:
        for branch in BRANCHES:
            key = patient_key(ability, branch)
            selected = [
                row for row in rows
                if row["cell_key"] == key
            ]
            by_patient[key] = {
                "mean_effective_patient_task_support_n": float(
                    np.mean([row["effective_patient_task_support_n"] for row in selected])
                ),
                "all_recovered": all(row["recovered"] for row in selected),
            }
    aggregate["by_patient"] = by_patient
    return aggregate


def _evaluate_stage(
    config: Any, learner: ContinuousTaskFirstSAC, *, split: str,
    scenarios: Sequence[ActionConditionedScenario], seed_base: int,
) -> dict[str, Any]:
    policy, policy_shard = _evaluate_policy(
        config, learner, split=split, scenarios=scenarios, seed_base=seed_base
    )
    fixed, fixed_shard = _evaluate_reference(
        config, split=split, name="fixed_k30", scenarios=scenarios, seed_base=seed_base
    )
    rule, rule_shard = _evaluate_reference(
        config, split=split, name="rule_aan", scenarios=scenarios, seed_base=seed_base
    )
    policy_provenance = ability_eval._provenance(policy)
    fixed_provenance = ability_eval._provenance(fixed)
    rule_provenance = ability_eval._provenance(rule)
    outcomes = {
        "policy": _aggregate_by_patient(policy),
        "fixed_k30": _aggregate_by_patient(fixed),
        "rule_aan": _aggregate_by_patient(rule),
    }
    key = "equal_weight_mean_effective_patient_task_support_n"
    patient_gates = {
        patient: outcomes["policy"]["by_patient"][patient][
            "mean_effective_patient_task_support_n"
        ] >= min(
            outcomes["fixed_k30"]["by_patient"][patient][
                "mean_effective_patient_task_support_n"
            ],
            outcomes["rule_aan"]["by_patient"][patient][
                "mean_effective_patient_task_support_n"
            ],
        )
        for patient in outcomes["policy"]["by_patient"]
    }
    gates = {
        "all_sessions_complete_finite": all(
            row["completed_by_time_limit"] and row["finite"]
            and not row["numerical_failure"]
            for rows in (policy, fixed, rule) for row in rows
        ),
        "all_policy_sessions_recover": all(
            row["recovered"] for row in outcomes["policy"]["episodes"]
        ),
        "controllers_exactly_paired": policy_provenance == fixed_provenance == rule_provenance,
        "policy_patient_contribution_not_lower_than_stronger_reference": outcomes[
            "policy"
        ]["aggregate"][key] >= max(
            outcomes["fixed_k30"]["aggregate"][key],
            outcomes["rule_aan"]["aggregate"][key],
        ),
        "no_patient_combination_below_both_references": all(patient_gates.values()),
        "no_robot_force_limit": all(
            row["robot_force_limit_count"] == 0
            for rows in (policy, fixed, rule) for row in rows
        ),
    }
    return {
        "split": split,
        "outcomes": outcomes,
        "provenance": policy_provenance,
        "gates": gates,
        "patient_gates": patient_gates,
        "all_gates_passed": all(gates.values()),
        "shards": [str(path.resolve()) for path in (policy_shard, fixed_shard, rule_shard)],
    }


def _long_sessions(config: Any, learner: ContinuousTaskFirstSAC) -> dict[str, Any]:
    long_config = replace(config, episode_seconds=300.0)
    base = action_conditioned_training_scenarios(
        abilities=ABILITIES,
        response_branches=BRANCHES,
        phases_rad=(0.0,),
        periods_seconds=(TEST_PERIOD,),
        initial_tracking_error_m=previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=LONG_SEED,
    )
    episodes = []
    shards = []
    for index, scenario in enumerate(base):
        scenario = replace(
            scenario,
            initial_phase_rad=TEST_PHASES[index % len(TEST_PHASES)],
        )
        shard = OUTPUT / "long_session_shards" / f"patient_{index:02d}"
        _configure_recorder_paths(shard)
        recorder = mechanism.RunRecorder(root=shard)
        env_seed = _seed(LONG_SEED, index)
        env = _single_scenario_env(
            long_config, scenario, scheduler_seed=env_seed,
            allowed_gaze_trials=TEST_GAZE, record=True,
        )
        try:
            episode = mechanism._run_episode(
                env=env, config=long_config, learner=learner, replay=None,
                recorder=recorder, episode_index=index, split="long_test_policy",
                exploration_targets=None, deterministic=True, reset_seed=env_seed,
            )
        finally:
            env.close()
            recorder.close()
        episodes.append(episode)
        shards.append(str(shard.resolve()))
    gates = {
        "nine_long_sessions_complete": len(episodes) == 9
        and all(row["decision_count"] == 600 for row in episodes),
        "all_long_sessions_finite": all(
            row["finite"] and not row["numerical_failure"] for row in episodes
        ),
        "no_long_session_force_limit": all(
            row["robot_force_limit_count"] == 0 for row in episodes
        ),
        "all_long_sessions_continue_deciding": all(
            row["completed_by_time_limit"] for row in episodes
        ),
    }
    return {
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "episodes": [mechanism._compact_episode(row) for row in episodes],
        "shards": shards,
    }


def _save_final_checkpoint(config: Any, learner: ContinuousTaskFirstSAC, status: str) -> None:
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "final balanced 72-level rehabilitation policy",
            "status": status,
            "model_retained_for_deployment": status == "final_simulation_candidate",
            "contract_sha256": _sha256(CONTRACT),
            "runner_sha256": _sha256(Path(__file__)),
            "history_steps": HISTORY_STEPS,
            "seeds": {
                "training": TRAIN_SEED,
                "exploration": EXPLORATION_SEED,
                "scheduler": SCHEDULER_SEED,
                "scenario": SCENARIO_SEED,
                "validation": VALIDATION_SEED,
                "test": TEST_SEED,
                "long": LONG_SEED,
            },
            "learner": learner.state_dict(),
        },
        CHECKPOINT,
    )


def _inventory() -> None:
    files = [path for path in OUTPUT.rglob("*") if path.is_file() and path != INVENTORY]
    _write_json(
        INVENTORY,
        {
            "artifacts": [
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
                for path in sorted(files)
            ]
        },
    )


def run() -> dict[str, Any]:
    preflight_result = preflight()
    if not preflight_result["all_passed"]:
        raise RuntimeError("final training preflight failed")
    if REPORT.exists():
        raise FileExistsError("final report already exists; refusing to rerun")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__)),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "preflight": preflight_result,
    }
    _write_json(MANIFEST, manifest)
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = approved_simulation_config("A")
    try:
        learner, training = _train(config)
        if not training["all_integrity_gates_passed"]:
            status = "stopped_training_integrity_failure"
            validation = test = long = None
        else:
            validation_scenarios = _evaluation_scenarios(
                phases=VALIDATION_PHASES, period=VALIDATION_PERIOD,
                seed_namespace=VALIDATION_SEED,
            )
            validation = _evaluate_stage(
                config, learner, split="validation",
                scenarios=validation_scenarios, seed_base=VALIDATION_SEED,
            )
            if not validation["all_gates_passed"]:
                status = "stopped_validation_scientific_failure"
                test = long = None
            else:
                test_scenarios = _evaluation_scenarios(
                    phases=TEST_PHASES, period=TEST_PERIOD,
                    seed_namespace=TEST_SEED,
                )
                test = _evaluate_stage(
                    config, learner, split="test",
                    scenarios=test_scenarios, seed_base=TEST_SEED,
                )
                if not test["all_gates_passed"]:
                    status = "stopped_final_test_scientific_failure"
                    long = None
                else:
                    long = _long_sessions(config, learner)
                    status = (
                        "final_simulation_candidate"
                        if long["all_gates_passed"]
                        else "stopped_long_session_failure"
                    )
        _save_final_checkpoint(config, learner, status)
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "scope": "final balanced 72-level rehabilitation training",
            "contract": str(CONTRACT.resolve()),
            "contract_sha256": _sha256(CONTRACT),
            "preflight": preflight_result,
            "training": training,
            "validation": validation,
            "test": test,
            "long_sessions": long,
            "model_retained_for_deployment": status == "final_simulation_candidate",
            "runtime_seconds": float(time.perf_counter() - started),
        }
        _write_json(REPORT, report)
        manifest.update(
            {
                "status": status,
                "ended_at": datetime.now().astimezone().isoformat(),
                "runtime_seconds": report["runtime_seconds"],
            }
        )
        _write_json(MANIFEST, manifest)
        return report
    except Exception as error:
        manifest.update(
            {
                "status": "mechanical_failure",
                "ended_at": datetime.now().astimezone().isoformat(),
                "failure_type": type(error).__name__,
                "failure_message": str(error),
            }
        )
        _write_json(MANIFEST, manifest)
        raise
    finally:
        if OUTPUT.exists():
            _inventory()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight()
        print(json.dumps(result, indent=2, default=_json_default))
        return 0 if result["all_passed"] else 2
    result = run()
    print(
        json.dumps(
            {
                "status": result["status"],
                "model_retained_for_deployment": result[
                    "model_retained_for_deployment"
                ],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if result["status"] == "final_simulation_candidate" else 2


if __name__ == "__main__":
    raise SystemExit(main())
