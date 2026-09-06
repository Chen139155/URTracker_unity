"""Run the approved posture-dependent response closed-loop learnability test."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import gzip
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from typing import Any, Iterable

import gymnasium as gym
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_k30_response_event_local_action_boundary_v10 as boundary  # noqa: E402
import analyze_k30_phase_separated_aan_v10 as phase_analysis  # noqa: E402
import train_k30_continuous_ability_axis_heldout_generalization_v10 as ability  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_k30_continuous_participation_response_heldout_v10 as prior  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    ActionConditionedPatientEnv,
    PatientResponseBranch,
)
from v10_candidates.continuous_task_first import (  # noqa: E402
    MeasuredTaskModeSupervisor,
    TaskMode,
)
import v10_candidates.continuous_task_first_sac as sac_module  # noqa: E402
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousOrderedHistory,
    ContinuousPolicyDecision,
    ContinuousTaskFirstBatch,
    ContinuousTaskFirstSAC,
    EqualCellContinuousReplay,
    qualified_block_therapeutic_reward,
)
from v10_candidates.cost_bearing_replay import TrackingCostActionRepeatWrapper  # noqa: E402
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.complete_session import decision_repeat_steps, decisions_per_episode  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_POSTURE_DEPENDENT_RESPONSE_CLOSED_LOOP_LEARNABILITY_CONTRACT.md"
PREFIX = ROOT / "reports" / "E1_K30_POSTURE_DEPENDENT_RESPONSE_LEARNABILITY"
REPORT = PREFIX.with_suffix(".json")
CHECKPOINT = PREFIX.with_suffix(".checkpoint.pt")
MANIFEST = PREFIX.with_suffix(".manifest.json")
PHYSICAL_NPZ = PREFIX.with_suffix(".physical_trace.npz")
PHYSICAL_JSONL = PREFIX.with_suffix(".physical_trace.jsonl.gz")
DECISION_NPZ = PREFIX.with_suffix(".decision_trace.npz")
DECISION_JSONL = PREFIX.with_suffix(".decision_trace.jsonl.gz")
EVENTS_CSV = PREFIX.with_suffix(".events.csv")
EPISODES_CSV = PREFIX.with_suffix(".episodes.csv")
TRAINING_CSV = PREFIX.with_suffix(".training.csv")
INVENTORY = PREFIX.with_suffix(".inventory.json")
CACHE_DIR = ROOT / "reports" / "E1_K30_POSTURE_DEPENDENT_RESPONSE_LEARNABILITY.initial_validation_cache"
ARTIFACT_PATHS = (
    REPORT, CHECKPOINT, MANIFEST, PHYSICAL_NPZ, PHYSICAL_JSONL,
    DECISION_NPZ, DECISION_JSONL, EVENTS_CSV, EPISODES_CSV,
    TRAINING_CSV, INVENTORY,
)

ABILITY = 0.50
BRANCH = PatientResponseBranch.CHALLENGE_RESPONSIVE.value
LOW_RECRUITMENT = 0.50
CONFIRMATION_SECONDS = 0.50
PERIOD_SECONDS = 8.0
EPISODE_SECONDS = 25.0
INITIAL_ERROR_M = 0.080
TOLERANCE_M = 0.020
RECOVERABLE_ERROR_M = 0.050
HISTORY_STEPS = 8
PHASES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)
PHASE_NAMES = ("0", "pi/2", "pi", "3pi/2")
REGISTERED_RESIDUALS = (-0.8, -0.2, 0.5, 1.2)
REGISTERED_DECISIONS = 8
RANDOM_DWELL_DECISIONS = 4
TRAIN_SEED = 2026081061
STAGE_A_SCHEDULER_SEED = 2026081062
STAGE_A_RANDOM_SEED = 2026081064
STAGE_B_SCHEDULER_SEED = 2026081065
EXPECTED_UPDATES = 800
PER_PHASE_BATCH = 16
REPLAY_CAPACITY = 1024

TRAIN_SPECS = (
    (23, 2694, 6425784111870861208),
    (0, 33, 5976524834853667002),
    (23, 2660, 8592673110129928081),
    (26, 1874, 5473401377666971028),
)
VALIDATION_SPECS = (
    (61, 2271, 9206729124074040853),
    (61, 2256, 7668800835436165119),
    (61, 2260, 7098076654507995185),
    (49, 4991, 4945167221668124023),
)
CELL_KEY = f"ability={ABILITY:.2f}|branch={BRANCH}|confirmation={CONFIRMATION_SECONDS:.2f}"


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
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _phase_name(phase: float) -> str:
    index = int(np.argmin(np.abs(np.asarray(PHASES) - float(phase))))
    if not np.isclose(PHASES[index], phase, atol=1e-12, rtol=0.0):
        raise ValueError(f"unknown phase {phase}")
    return PHASE_NAMES[index]


def _spec_rows(values: tuple[tuple[int, int, int], ...], *, split: str) -> list[dict[str, Any]]:
    return [
        {
            "split": split,
            "phase_index": index,
            "phase_name": PHASE_NAMES[index],
            "phase_rad": PHASES[index],
            "source_sequence_index": source,
            "source_start_index": start,
            "episode_seed": seed,
        }
        for index, (source, start, seed) in enumerate(values)
    ]


def _stage_a_schedule() -> list[dict[str, Any]]:
    rng = np.random.default_rng(STAGE_A_SCHEDULER_SEED)
    rows = [
        {"phase_index": phase_index, "registered_residual": residual}
        for phase_index in range(4)
        for residual in REGISTERED_RESIDUALS
    ]
    rows = [rows[int(index)] for index in rng.permutation(len(rows))]
    random_rng = np.random.default_rng(STAGE_A_RANDOM_SEED)
    for episode_index, row in enumerate(rows):
        row.update(
            {
                "episode_index": episode_index,
                "phase_name": PHASE_NAMES[row["phase_index"]],
                "post_window_residuals": random_rng.uniform(
                    REGISTERED_RESIDUALS[0], REGISTERED_RESIDUALS[-1], size=13
                ).tolist(),
            }
        )
    return rows


def _stage_b_schedule() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cycle in range(6):
        order = tuple((slot + cycle) % 4 for slot in range(4))
        for slot, phase_index in enumerate(order):
            rows.append(
                {
                    "episode_index": 16 + cycle * 4 + slot,
                    "cycle_index": cycle,
                    "cycle_slot": slot,
                    "phase_index": phase_index,
                    "phase_name": PHASE_NAMES[phase_index],
                }
            )
    return rows


class RegisteredExploration:
    """Stateful Stage-A behavior policy; response outcomes never alter actions."""

    def __init__(self, registered_residual: float, post_window_residuals: Iterable[float]) -> None:
        self.registered_residual = float(registered_residual)
        self.post_window_residuals = tuple(float(value) for value in post_window_residuals)
        self.window_start: int | None = None

    def residual(self, decision_index: int, *, event_seen: bool, response_triggered: bool) -> tuple[float, str]:
        del response_triggered
        if self.window_start is None and event_seen:
            self.window_start = int(decision_index)
        if self.window_start is None:
            return 0.0, "stage_a_pre_event_k30"
        offset = int(decision_index) - self.window_start
        if offset < REGISTERED_DECISIONS:
            return self.registered_residual, "stage_a_registered_event_window"
        segment = (offset - REGISTERED_DECISIONS) // RANDOM_DWELL_DECISIONS
        if segment >= len(self.post_window_residuals):
            segment = len(self.post_window_residuals) - 1
        return self.post_window_residuals[segment], "stage_a_two_second_random_dwell"


def _initial_center_offset(env: ActionConditionedPatientEnv, phase: float) -> np.ndarray:
    trajectory = env.cfg.trajectory
    radial = np.asarray([np.cos(phase), np.sin(phase)], dtype=np.float64)
    center = np.asarray([trajectory.center_x_m, trajectory.center_y_m], dtype=np.float64)
    target = center + trajectory.radius_m * radial
    return env.arm.inverse_kinematics(center) - env.arm.inverse_kinematics(target)


class ExactScenarioEnv(gym.Wrapper):
    """Recreate one approved phase/source/seed combination on every reset."""

    def __init__(self, config: Any, spec: dict[str, Any], *, scenario_id: int) -> None:
        self.scenario_spec = dict(spec)
        self.scenario_id = int(scenario_id)
        base = ActionConditionedPatientEnv(
            config,
            response_branch=PatientResponseBranch.CHALLENGE_RESPONSIVE,
            ability=ABILITY,
            low_participation_recruitment_fraction=LOW_RECRUITMENT,
            seed=int(spec["episode_seed"]),
        )
        super().__init__(base)
        self.metadata: dict[str, Any] = {}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if options:
            raise ValueError("exact scenario owns reset options")
        episode_seed = int(self.scenario_spec["episode_seed"])
        if seed is not None and int(seed) != episode_seed:
            raise ValueError("reset seed does not match exact scenario")
        phase = float(self.scenario_spec["phase_rad"])
        self.env.configure_episode(
            response_branch=PatientResponseBranch.CHALLENGE_RESPONSIVE,
            ability=ABILITY,
            low_participation_recruitment_fraction=LOW_RECRUITMENT,
            response_confirmation_seconds=CONFIRMATION_SECONDS,
        )
        allowed = (
            set(range(36))
            if self.scenario_spec["split"] == "training"
            else set(range(36, 64))
        )
        observation, info = self.env.reset(
            seed=episode_seed,
            options={
                "trajectory_period_seconds": PERIOD_SECONDS,
                "initial_phase_rad": phase,
                "initial_joint_offset_rad": _initial_center_offset(self.env, phase),
                "allowed_gaze_source_indices": allowed,
            },
        )
        actual = (
            int(info["candidate_source_sequence_index"]),
            int(info["candidate_source_start_index"]),
        )
        expected = (
            int(self.scenario_spec["source_sequence_index"]),
            int(self.scenario_spec["source_start_index"]),
        )
        if actual != expected:
            raise RuntimeError(f"exact gaze mapping mismatch: {actual} != {expected}")
        self.metadata = {
            "training_scenario_id": self.scenario_id,
            "training_scenario_group_id": int(self.scenario_spec["phase_index"]),
            "training_schedule_epoch": 0,
            "training_episode_index": 0,
            "training_declared_scenario_seed": episode_seed,
            "training_episode_seed": episode_seed,
            "training_response_branch": BRANCH,
            "training_declared_initial_tracking_error_m": INITIAL_ERROR_M,
            "training_gaze_source_sequence_index": actual[0],
            "training_gaze_source_start_index": actual[1],
            "training_response_confirmation_seconds": CONFIRMATION_SECONDS,
            "episode_initial_ability": ABILITY,
            "initial_phase_rad": phase,
        }
        info.update(self.metadata)
        return observation, info

    def step(self, action: np.ndarray):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info.update(self.metadata)
        return observation, reward, terminated, truncated, info


def _make_env(config: Any, spec: dict[str, Any], *, scenario_id: int, record: bool):
    wrapped = ExactScenarioEnv(config, spec, scenario_id=scenario_id)
    repeat = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        wrapped,
        repeat_steps=repeat,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision, repeat
        ),
        record_paper_physical_trace=record,
    )


def _configure_recorder_paths() -> None:
    mechanism.PHYSICAL_NPZ = PHYSICAL_NPZ
    mechanism.PHYSICAL_JSONL = PHYSICAL_JSONL
    mechanism.DECISION_NPZ = DECISION_NPZ
    mechanism.DECISION_JSONL = DECISION_JSONL
    mechanism.EVENTS_CSV = EVENTS_CSV
    mechanism.EPISODES_CSV = EPISODES_CSV
    mechanism.TRAINING_CSV = TRAINING_CSV
    mechanism.HISTORY_STEPS = HISTORY_STEPS
    mechanism.TOLERANCE_M = TOLERANCE_M


DECISION_EXTRA_FIELDS = (
    "phase_name", "history_observations", "history_previous_actions", "history_valid",
    "next_history_observations", "next_history_previous_actions", "next_history_valid",
    "exploration_registered_residual", "exploration_window_start_decision",
    "actor_distribution_mean_pre_tanh", "actor_distribution_log_std",
    "actor_distribution_deterministic_action", "temperature_alpha",
    "tracking_critic_first_requested", "tracking_critic_second_requested",
    "therapeutic_critic_first_requested", "therapeutic_critic_second_requested",
    "tracking_target", "therapeutic_discounted_target",
    "tracking_td_absolute_max", "therapeutic_td_absolute_max", "learner_update_count",
)


def _extend_recorder(recorder: mechanism.RunRecorder) -> None:
    boundary._extend_recorder(recorder)
    for key in DECISION_EXTRA_FIELDS:
        recorder.decision_core.setdefault(key, [])


def _new_learner(config: Any, observation_dim: int) -> ContinuousTaskFirstSAC:
    return ContinuousTaskFirstSAC(
        observation_dim,
        action_contract=ActionContract(config.action_profile),
        seed=TRAIN_SEED,
        gamma=0.95,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
    )


def _critic_fields(
    learner: ContinuousTaskFirstSAC,
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
    next_state: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    action: float,
    next_applied_action: float,
    next_mode: TaskMode,
    tracking_target: float,
    therapeutic_reward: float,
    terminated: bool,
) -> dict[str, Any]:
    observations = torch.as_tensor(state[0], dtype=torch.float32).unsqueeze(0)
    previous = torch.as_tensor(state[1], dtype=torch.float32).unsqueeze(0)
    valid = torch.as_tensor(state[2], dtype=torch.float32).unsqueeze(0)
    next_observations = torch.as_tensor(next_state[0], dtype=torch.float32).unsqueeze(0)
    next_previous = torch.as_tensor(next_state[1], dtype=torch.float32).unsqueeze(0)
    next_valid = torch.as_tensor(next_state[2], dtype=torch.float32).unsqueeze(0)
    action_tensor = torch.tensor([[float(action)]], dtype=torch.float32)
    with torch.no_grad():
        masked_observations, masked_previous = sac_module._masked_histories(
            observations, previous, valid
        )
        mean, log_std, _ = learner.actor.distribution_parameters(
            masked_observations, masked_previous
        )
        tracking_first, tracking_second = sac_module._critic_last_values(
            learner.tracking_critics, observations, previous, valid, action_tensor
        )
        therapy_first, therapy_second = sac_module._critic_last_values(
            learner.therapeutic_critics, observations, previous, valid, action_tensor
        )
        data = {
            "next_observations": next_observations,
            "next_previous_actions": next_previous,
            "next_valid": next_valid,
            "next_applied_actions": torch.tensor([[next_applied_action]], dtype=torch.float32),
            "next_modes": torch.tensor([sac_module.MODE_TO_INDEX[next_mode]], dtype=torch.long),
        }
        rng_state = torch.random.get_rng_state()
        try:
            next_action, next_log_probability, _ = learner._target_next_path(data)
        finally:
            torch.random.set_rng_state(rng_state)
        target_first, target_second = sac_module._critic_last_values(
            learner.target_therapeutic_critics,
            next_observations, next_previous, next_valid, next_action,
        )
        bootstrap = torch.minimum(target_first, target_second) - learner.alpha.detach() * next_log_probability
        therapeutic_target = float(therapeutic_reward) + learner.gamma * (1.0 - float(terminated)) * float(bootstrap.item())
    return {
        "actor_distribution_mean_pre_tanh": float(mean[0, -1, 0]),
        "actor_distribution_log_std": float(log_std[0, -1, 0]),
        "actor_distribution_deterministic_action": float(torch.tanh(mean[0, -1, 0])),
        "temperature_alpha": float(learner.alpha.detach()),
        "tracking_critic_first_requested": float(tracking_first.item()),
        "tracking_critic_second_requested": float(tracking_second.item()),
        "therapeutic_critic_first_requested": float(therapy_first.item()),
        "therapeutic_critic_second_requested": float(therapy_second.item()),
        "tracking_target": float(tracking_target),
        "therapeutic_discounted_target": therapeutic_target,
        "tracking_td_absolute_max": float(
            max(abs(float(tracking_first.item()) - tracking_target), abs(float(tracking_second.item()) - tracking_target))
        ),
        "therapeutic_td_absolute_max": float(
            max(abs(float(therapy_first.item()) - therapeutic_target), abs(float(therapy_second.item()) - therapeutic_target))
        ),
        "learner_update_count": int(learner.update_count),
    }


def _run_episode(
    *,
    config: Any,
    learner: ContinuousTaskFirstSAC,
    recorder: mechanism.RunRecorder,
    spec: dict[str, Any],
    episode_index: int,
    split: str,
    replay: EqualCellContinuousReplay | None,
    exploration: RegisteredExploration | None,
    deterministic: bool,
) -> dict[str, Any]:
    env = _make_env(config, spec, scenario_id=episode_index + 1, record=True)
    observation, reset_info = env.reset(seed=int(spec["episode_seed"]))
    history = ContinuousOrderedHistory(int(env.observation_space.shape[0]), HISTORY_STEPS)
    history.append(observation, None)
    supervisor = MeasuredTaskModeSupervisor(TOLERANCE_M)
    contract = ActionContract(config.action_profile)
    current_applied_residual = 0.0
    previous_executed_residual = 0.0
    event_seen = bool(reset_info.get("candidate_response_eligible", False))
    response_triggered = bool(reset_info.get("candidate_response_triggered", False))
    trace: list[dict[str, Any]] = []
    terminated = truncated = False
    try:
        for decision_index in range(decisions_per_episode(config)):
            state = history.snapshot()
            start_observation = np.asarray(observation, dtype=np.float64).copy()
            mode = supervisor.mode
            policy_decision: ContinuousPolicyDecision | None = None
            if exploration is None:
                policy_decision = learner.decide(
                    *state,
                    mode=mode,
                    current_applied_residual=current_applied_residual,
                    deterministic=deterministic,
                )
                requested_normalized = float(policy_decision.selected_normalized_target)
                selection_mode = policy_decision.selection_branch
                registered_residual = None
            else:
                requested_residual, selection_mode = exploration.residual(
                    decision_index,
                    event_seen=event_seen,
                    response_triggered=response_triggered,
                )
                requested_normalized = float(
                    contract.residual_to_normalized([requested_residual])[0]
                )
                registered_residual = exploration.registered_residual

            next_observation, _, terminated, truncated, info = env.step(
                np.asarray([requested_normalized], dtype=np.float32)
            )
            event_seen = event_seen or bool(
                np.any(np.asarray(info.get("macro_candidate_response_eligible", []), dtype=bool))
            )
            response_triggered = response_triggered or bool(
                np.any(np.asarray(info.get("macro_candidate_response_triggered", []), dtype=bool))
            )
            block_median = float(np.median(np.asarray(info["macro_tracking_errors_m"], dtype=float)))
            next_mode = supervisor.observe_completed_block(block_median).current_mode
            executed_residual = float(np.asarray(info["policy_action"]).reshape(-1)[0])
            current_applied_normalized = float(
                contract.residual_to_normalized([current_applied_residual])[0]
            )
            next_applied_normalized = float(
                contract.residual_to_normalized([executed_residual])[0]
            )
            therapeutic_reward, components = qualified_block_therapeutic_reward(
                block_median_error_m=block_median,
                patient_support_impulse_n_s=float(
                    info["macro_patient_active_task_support_impulse_n_s"]
                ),
                robot_support_impulse_n_s=float(
                    info["macro_robot_task_support_impulse_n_s"]
                ),
                executed_residual=executed_residual,
                previous_executed_residual=previous_executed_residual,
            )
            next_history = copy.deepcopy(history)
            next_history.append(next_observation, requested_normalized)
            next_state = next_history.snapshot()
            tracking_target = block_median / TOLERANCE_M - 1.0
            if replay is not None:
                replay.add(
                    observations=state[0], previous_actions=state[1], valid=state[2],
                    action=requested_normalized,
                    current_applied_action=current_applied_normalized,
                    next_observations=next_state[0],
                    next_previous_actions=next_state[1], next_valid=next_state[2],
                    next_applied_action=next_applied_normalized,
                    tracking_signed_margin=tracking_target,
                    therapeutic_reward=therapeutic_reward,
                    mode=mode, next_mode=next_mode, terminated=bool(terminated),
                    cell_key=CELL_KEY,
                )
            row = mechanism._continuous_trace_row(
                config=config,
                decision_index=decision_index,
                start_observation=start_observation,
                next_observation=next_observation,
                requested_normalized=requested_normalized,
                therapeutic_reward=therapeutic_reward,
                reward_components=components,
                info=info,
                mode=mode,
                next_mode=next_mode,
                selection_mode=selection_mode,
                policy_decision=policy_decision,
            )
            row.update(
                {
                    "phase_name": str(spec["phase_name"]),
                    "history_observations": state[0].tolist(),
                    "history_previous_actions": state[1].tolist(),
                    "history_valid": state[2].tolist(),
                    "next_history_observations": next_state[0].tolist(),
                    "next_history_previous_actions": next_state[1].tolist(),
                    "next_history_valid": next_state[2].tolist(),
                    "exploration_registered_residual": registered_residual,
                    "exploration_window_start_decision": (
                        exploration.window_start if exploration is not None else None
                    ),
                    **_critic_fields(
                        learner, state, next_state,
                        action=requested_normalized,
                        next_applied_action=next_applied_normalized,
                        next_mode=next_mode,
                        tracking_target=tracking_target,
                        therapeutic_reward=therapeutic_reward,
                        terminated=bool(terminated),
                    ),
                }
            )
            boundary._augment_physical_response_fields(row)
            recorded = recorder.append_decision(
                row, split=split, episode_index=episode_index, cell_key=CELL_KEY
            )
            trace.append(recorded)
            history = next_history
            observation = next_observation
            current_applied_residual = executed_residual
            previous_executed_residual = executed_residual
            if terminated or truncated:
                break
    finally:
        env.close()
    episode = mechanism._episode_summary(
        episode_index=episode_index,
        reset_info=reset_info,
        trace=trace,
        terminated=terminated,
        truncated=truncated,
    )
    episode.update(
        {
            "cell_key": CELL_KEY,
            "phase_name": str(spec["phase_name"]),
            "split": split,
            "exploration_registered_residual": (
                exploration.registered_residual if exploration is not None else None
            ),
            "exploration_window_start_decision": (
                exploration.window_start if exploration is not None else None
            ),
        }
    )
    recorder.episodes.append({
        "split": split,
        **mechanism._compact_episode(episode),
    })
    return episode


def _combine_phase_batches(batches: list[ContinuousTaskFirstBatch]) -> ContinuousTaskFirstBatch:
    if len(batches) != len(PHASES):
        raise ValueError("one batch per phase is required")
    array_fields = (
        "observations", "previous_actions", "valid", "actions",
        "current_applied_actions", "next_observations", "next_previous_actions",
        "next_valid", "next_applied_actions", "tracking_signed_margins",
        "therapeutic_rewards", "modes", "next_modes", "terminated",
    )
    values = {
        field: np.concatenate([getattr(batch, field) for batch in batches], axis=0)
        for field in array_fields
    }
    return ContinuousTaskFirstBatch(
        **values,
        cell_keys=tuple(key for batch in batches for key in batch.cell_keys),
    )


def _perform_updates(
    learner: ContinuousTaskFirstSAC,
    replays: list[EqualCellContinuousReplay],
    recorder: mechanism.RunRecorder,
    *,
    count: int,
    after_episode_index: int,
    update_stage: str,
    sampled_counts: Counter[str],
) -> list[dict[str, Any]]:
    rows = []
    for _ in range(count):
        phase_batches = [replay.sample_equal(PER_PHASE_BATCH) for replay in replays]
        batch = _combine_phase_batches(phase_batches)
        update = learner.update(batch)
        row = {
            "update_index": learner.update_count,
            "after_episode_index": after_episode_index,
            "update_stage": update_stage,
            **asdict(update),
            **{f"sample_count_phase_{name}": PER_PHASE_BATCH for name in PHASE_NAMES},
        }
        for name in PHASE_NAMES:
            sampled_counts[name] += PER_PHASE_BATCH
        recorder.training.append(row)
        rows.append(row)
        if not update.all_finite:
            raise RuntimeError("learner update became non-finite")
    return rows


def _segment_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    duration = max(len(rows) * 0.5, np.finfo(float).eps)
    qualified = [row for row in rows if row["block_median_tracking_error_m"] <= TOLERANCE_M]
    return {
        "decision_count": len(rows),
        "undiscounted_therapeutic_return": float(sum(row["therapeutic_reward"] for row in rows)),
        "qualified_fraction": float(len(qualified) / len(rows)) if rows else None,
        "patient_task_support_n": float(
            sum(row["block_patient_active_task_support_impulse_n_s"] for row in qualified) / duration
        ),
        "robot_task_support_n": float(
            sum(row["block_robot_task_support_impulse_n_s"] for row in qualified) / duration
        ),
    }


def _event_segments(trace: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        index for index, row in enumerate(trace)
        if any(row.get("candidate_response_eligible_trace", []))
    ]
    triggered = [
        index for index, row in enumerate(trace)
        if any(row.get("candidate_response_triggered_trace", []))
    ]
    event_index = eligible[0] if eligible else len(trace)
    response_index = triggered[0] if triggered else len(trace)
    event_stop = min(max(response_index + 1, event_index + 1), len(trace))
    return {
        "event_first_decision": eligible[0] if eligible else None,
        "response_first_decision": triggered[0] if triggered else None,
        "pre_event": _segment_metrics(trace[:event_index]),
        "event_to_response_or_end": _segment_metrics(trace[event_index:event_stop]),
        "post_response": _segment_metrics(trace[event_stop:]),
    }


def _episode_outcome(episode: dict[str, Any]) -> dict[str, Any]:
    trace = episode["decision_trace"]
    base = ability._episode_outcomes(episode)
    phase = phase_analysis._episode_phase_metrics(episode)
    rewards = np.asarray([row["therapeutic_reward"] for row in trace], dtype=np.float64)
    return {
        **base,
        "phase_name": episode["phase_name"],
        "decision_count": int(episode["decision_count"]),
        "undiscounted_therapeutic_return": float(np.sum(rewards)),
        "discounted_therapeutic_return": float(
            np.sum(rewards * np.power(0.95, np.arange(len(rewards))))
        ),
        "patient_support_share": phase["qualified_patient_support_share_by_impulse"],
        "action_total_variation": phase["action_total_variation"],
        "requalification_count": phase["requalification_count"],
        "longest_post_recovery_unqualified_seconds": phase[
            "longest_post_recovery_unqualified_seconds"
        ],
        "response_triggered": bool(
            episode["candidate_response_audit"]["response_triggered"]
        ),
        "event_segments": _event_segments(trace),
        "mean_tracking_td_absolute_max": float(
            np.mean([row["tracking_td_absolute_max"] for row in trace])
        ),
        "mean_therapeutic_td_absolute_max": float(
            np.mean([row["therapeutic_td_absolute_max"] for row in trace])
        ),
    }


def _aggregate_outcomes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [_episode_outcome(episode) for episode in episodes]
    keys = (
        "effective_patient_task_support_n", "effective_robot_task_support_n",
        "effective_patient_positive_power_w", "effective_robot_positive_power_w",
        "qualified_fraction", "recovery_time_seconds",
        "normalized_excess_error_area_seconds", "speed_mean_mps", "speed_p95_mps",
        "acceleration_p95_mps2", "undiscounted_therapeutic_return",
        "discounted_therapeutic_return", "patient_support_share",
        "action_total_variation", "requalification_count",
        "longest_post_recovery_unqualified_seconds",
        "mean_tracking_td_absolute_max", "mean_therapeutic_td_absolute_max",
    )
    aggregate = {
        f"equal_weight_mean_{key}": float(np.mean([row[key] for row in rows]))
        for key in keys
        if all(row.get(key) is not None for row in rows)
    }
    return {
        "episodes": rows,
        "aggregate": aggregate,
        "by_phase": {row["phase_name"]: row for row in rows},
    }


def _critic_action_scan(
    learner: ContinuousTaskFirstSAC,
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    normalized_grid = np.linspace(-1.0, 1.0, 41, dtype=np.float32)
    contract = learner.action_contract
    residual_grid = np.asarray(
        [contract.normalized_to_residual([value])[0] for value in normalized_grid],
        dtype=np.float64,
    )
    phase_curves = {}
    tracking_spans: list[float] = []
    therapeutic_spans: list[float] = []
    for episode in episodes:
        selected_curve = None
        for row in episode["decision_trace"]:
            observations = np.asarray(row["history_observations"], dtype=np.float32)
            previous = np.asarray(row["history_previous_actions"], dtype=np.float32)
            valid = np.asarray(row["history_valid"], dtype=np.float32)
            count = len(normalized_grid)
            obs = torch.as_tensor(np.repeat(observations[None], count, axis=0))
            prev = torch.as_tensor(np.repeat(previous[None], count, axis=0))
            mask = torch.as_tensor(np.repeat(valid[None], count, axis=0))
            actions = torch.as_tensor(normalized_grid[:, None])
            with torch.no_grad():
                tf, ts = sac_module._critic_last_values(
                    learner.tracking_critics, obs, prev, mask, actions
                )
                qf, qs = sac_module._critic_last_values(
                    learner.therapeutic_critics, obs, prev, mask, actions
                )
                tracking = torch.maximum(tf, ts).numpy()
                therapy = torch.minimum(qf, qs).numpy()
            tracking_spans.append(float(np.ptp(tracking)))
            therapeutic_spans.append(float(np.ptp(therapy)))
            if selected_curve is None and any(row.get("candidate_response_eligible_trace", [])):
                selected_curve = {
                    "decision_index": int(row["decision_index"]),
                    "normalized_action": normalized_grid.tolist(),
                    "delta_k": residual_grid.tolist(),
                    "tracking_conservative": tracking.tolist(),
                    "therapeutic_conservative": therapy.tolist(),
                }
        phase_curves[episode["phase_name"]] = selected_curve
    return {
        "action_grid_count": len(normalized_grid),
        "mean_tracking_value_span": float(np.mean(tracking_spans)),
        "median_tracking_value_span": float(np.median(tracking_spans)),
        "mean_therapeutic_value_span": float(np.mean(therapeutic_spans)),
        "median_therapeutic_value_span": float(np.median(therapeutic_spans)),
        "first_event_history_curves_by_phase": phase_curves,
    }


def _canonical_provenance(episode: dict[str, Any]) -> dict[str, Any]:
    return {
        "initial_phase_rad": float(episode["initial_phase_rad"]),
        "episode_seed": int(episode["episode_seed"]),
        "gaze_source_sequence_index": int(episode["gaze_source_sequence_index"]),
        "gaze_source_start_index": int(episode["gaze_source_start_index"]),
    }


def _expected_validation_provenance() -> list[dict[str, Any]]:
    return [
        {
            "initial_phase_rad": float(PHASES[index]),
            "episode_seed": int(seed),
            "gaze_source_sequence_index": int(source),
            "gaze_source_start_index": int(start),
        }
        for index, (source, start, seed) in enumerate(VALIDATION_SPECS)
    ]


def _reference_payload() -> dict[str, Any]:
    old = prior._old_reference_payload()
    controllers = old["controllers"]
    return {
        "fixed_k30": prior._aggregate_rows(controllers["fixed_k30"]["episodes"]),
        "rule_aan": prior._aggregate_rows(controllers["rule_aan"]["episodes"]),
        "provenance": {
            name: sorted([
                {key: row[key] for key in _expected_validation_provenance()[0]}
                for row in controllers[name]["provenance"]
            ], key=lambda row: row["initial_phase_rad"])
            for name in ("fixed_k30", "rule_aan")
        },
        "source_report": str(prior.OLD_REPORT.resolve()),
        "source_report_sha256": old["report_sha256"],
        "source_inventory": str(prior.OLD_INVENTORY.resolve()),
        "source_inventory_sha256": old["inventory_sha256"],
    }


def _source_map(config: Any, values: tuple[tuple[int, int, int], ...], *, split: str) -> list[dict[str, Any]]:
    rows = []
    for index, spec in enumerate(_spec_rows(values, split=split)):
        env = _make_env(config, spec, scenario_id=index + 1, record=False)
        try:
            observation, info = env.reset(seed=int(spec["episode_seed"]))
            rows.append(
                {
                    **spec,
                    "observation_dim": int(np.asarray(observation).shape[0]),
                    "actual_source_sequence_index": int(
                        info["training_gaze_source_sequence_index"]
                    ),
                    "actual_source_start_index": int(
                        info["training_gaze_source_start_index"]
                    ),
                    "actual_episode_seed": int(info["training_episode_seed"]),
                    "initial_tracking_error_m": float(info["raw_observation"]["e_current_m"]),
                    "response_confirmation_seconds": float(
                        info["training_response_confirmation_seconds"]
                    ),
                }
            )
        finally:
            env.close()
    return rows


def preflight() -> dict[str, Any]:
    _configure_recorder_paths()
    config = k30._temporary_k30_config()
    stage_a = _stage_a_schedule()
    stage_b = _stage_b_schedule()
    training_map = _source_map(config, TRAIN_SPECS, split="training")
    validation_map = _source_map(config, VALIDATION_SPECS, split="validation")
    old = prior._old_reference_payload()
    report_entry = old["report_entry"]
    old_provenance = sorted([
        {
            key: row[key]
            for key in _expected_validation_provenance()[0]
        }
        for row in old["controllers"]["fixed_k30"]["provenance"]
    ], key=lambda row: row["initial_phase_rad"])
    learner_gamma = _new_learner(config, 13).gamma
    phase_registered = {
        name: sorted(
            row["registered_residual"]
            for row in stage_a
            if row["phase_name"] == name
        )
        for name in PHASE_NAMES
    }
    stage_b_counts = Counter(row["phase_name"] for row in stage_b)
    gates = {
        "configuration_is_k30": math.isclose(config.base_k_n_per_m, 30.0),
        "observation_dimension_is_thirteen": all(
            row["observation_dim"] == 13 for row in training_map + validation_map
        ),
        "exact_training_mapping_reproduced": all(
            row["actual_source_sequence_index"] == row["source_sequence_index"]
            and row["actual_source_start_index"] == row["source_start_index"]
            and row["actual_episode_seed"] == row["episode_seed"]
            for row in training_map
        ),
        "exact_validation_mapping_reproduced": all(
            row["actual_source_sequence_index"] == row["source_sequence_index"]
            and row["actual_source_start_index"] == row["source_start_index"]
            and row["actual_episode_seed"] == row["episode_seed"]
            for row in validation_map
        ),
        "all_scenarios_start_at_eighty_mm": all(
            math.isclose(row["initial_tracking_error_m"], INITIAL_ERROR_M, abs_tol=1e-10)
            for row in training_map + validation_map
        ),
        "response_confirmation_is_half_second": all(
            math.isclose(row["response_confirmation_seconds"], CONFIRMATION_SECONDS)
            for row in training_map + validation_map
        ),
        "stage_a_exact_sixteen_and_four_per_phase": len(stage_a) == 16
        and Counter(row["phase_name"] for row in stage_a) == Counter({name: 4 for name in PHASE_NAMES}),
        "stage_a_registered_amplitudes_exact": all(
            np.allclose(phase_registered[name], sorted(REGISTERED_RESIDUALS))
            for name in PHASE_NAMES
        ),
        "stage_b_exact_twenty_four_and_six_per_phase": len(stage_b) == 24
        and stage_b_counts == Counter({name: 6 for name in PHASE_NAMES}),
        "training_and_validation_gaze_sources_disjoint": {
            row["source_sequence_index"] for row in training_map
        }.isdisjoint({row["source_sequence_index"] for row in validation_map}),
        "old_reference_report_hash_matches_inventory": report_entry is not None
        and report_entry.get("sha256") == old["report_sha256"],
        "old_reference_provenance_exact": old_provenance == _expected_validation_provenance(),
        "old_fixed_and_rule_provenance_equal": old["controllers"]["fixed_k30"]["provenance"]
        == old["controllers"]["rule_aan"]["provenance"],
        "learner_discount_is_point_nine_five_per_decision": math.isclose(
            learner_gamma, 0.95
        ),
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "gates": gates,
        "all_passed": all(gates.values()),
        "training_source_map": training_map,
        "validation_source_map": validation_map,
        "stage_a_schedule": stage_a,
        "stage_b_schedule": stage_b,
        "reward_path": {
            "decision_interval_seconds": 0.5,
            "gamma_per_decision": 0.95,
            "nominal_physical_horizon_seconds": 10.0,
            "environment_diagnostic_reward_gamma_per_decision": float(
                config.reward_discount_gamma_per_decision
            ),
            "therapeutic_reward": "qualified * ((patient_support_impulse - robot_support_impulse) / 7.5 - 0.1 * abs(delta_k_t - delta_k_t_minus_1))",
            "tracking_target": "block_median_tracking_error_m / 0.020 - 1.0",
            "actor_and_temperature_update_scope": "therapy mode with tracking-Critic-feasible Actor proposal",
        },
    }


def smoke(config: Any) -> dict[str, Any]:
    spec = _spec_rows(TRAIN_SPECS, split="training")[0]
    schedule = _stage_a_schedule()[0]
    with tempfile.TemporaryDirectory(prefix="v10_posture_learnability_smoke_") as folder:
        recorder = mechanism.RunRecorder(root=Path(folder))
        _extend_recorder(recorder)
        probe = _make_env(config, spec, scenario_id=1, record=False)
        observation_dim = int(probe.observation_space.shape[0])
        probe.close()
        learner = _new_learner(config, observation_dim)
        exploration = RegisteredExploration(
            schedule["registered_residual"], schedule["post_window_residuals"]
        )
        try:
            episode = _run_episode(
                config=config, learner=learner, recorder=recorder, spec=spec,
                episode_index=0, split="nonformal_smoke", replay=None,
                exploration=exploration, deterministic=True,
            )
        finally:
            recorder.close()
        with np.load(recorder.physical_npz) as physical, np.load(
            recorder.decision_npz
        ) as decision:
            physical_rows_reloaded = physical["tracking_error_m"].shape == (1250,)
            decision_rows_reloaded = decision["decision_index"].shape == (50,)
        gates = {
            "one_complete_smoke_episode": episode["completed_by_time_limit"]
            and episode["decision_count"] == 50 and episode["physical_step_count"] == 1250,
            "ordered_decision_and_physical_rows": recorder.decision_count == 50
            and recorder.physical_count == 1250,
            "decision_npz_reload_complete": decision_rows_reloaded,
            "physical_npz_reload_complete": physical_rows_reloaded,
            "mechanical_response_support_recorded": all(
                len(row["candidate_response_robot_support_n_trace"]) == 25
                for row in episode["decision_trace"]
            ),
            "history_shape_complete": all(
                np.asarray(row["history_observations"]).shape == (8, 13)
                and np.asarray(row["history_previous_actions"]).shape == (8, 1)
                for row in episode["decision_trace"]
            ),
            "critic_and_reward_diagnostics_finite": all(
                np.isfinite(
                    [
                        row["tracking_critic_first_requested"],
                        row["tracking_critic_second_requested"],
                        row["therapeutic_critic_first_requested"],
                        row["therapeutic_critic_second_requested"],
                        row["therapeutic_discounted_target"],
                    ]
                ).all()
                for row in episode["decision_trace"]
            ),
            "zero_learner_updates": learner.update_count == 0,
            "no_robot_force_limit": episode["robot_force_limit_count"] == 0,
        }
    assert_patient_specific_primary_gates(gates)
    return {"gates": gates, "all_passed": all(gates.values())}


def _stage_a_gates(episodes: list[dict[str, Any]]) -> tuple[dict[str, bool], dict[str, Any]]:
    response_by_phase: dict[str, list[bool]] = {name: [] for name in PHASE_NAMES}
    amplitudes_by_phase: dict[str, list[float]] = {name: [] for name in PHASE_NAMES}
    complete_response_traces = True
    for episode in episodes:
        start = episode["exploration_window_start_decision"]
        registered_rows = (
            episode["decision_trace"][start : start + REGISTERED_DECISIONS]
            if start is not None else []
        )
        triggered = any(
            any(row.get("candidate_response_triggered_trace", []))
            for row in registered_rows
        )
        response_by_phase[episode["phase_name"]].append(triggered)
        amplitudes_by_phase[episode["phase_name"]].append(
            float(episode["exploration_registered_residual"])
        )
        if triggered:
            trigger_rows = [
                row for row in episode["decision_trace"]
                if any(row.get("candidate_response_triggered_trace", []))
            ]
            complete_response_traces &= bool(
                start is not None
                and trigger_rows
                and episode["decision_count"] == 50
                and all(len(row["candidate_response_robot_support_n_trace"]) == 25 for row in trigger_rows)
            )
    counts = Counter(episode["phase_name"] for episode in episodes)
    gates = {
        "exact_sixteen_complete_stage_a_episodes": len(episodes) == 16
        and all(episode["completed_by_time_limit"] for episode in episodes),
        "four_episodes_per_phase": counts == Counter({name: 4 for name in PHASE_NAMES}),
        "registered_amplitudes_once_per_phase": all(
            np.allclose(sorted(amplitudes_by_phase[name]), sorted(REGISTERED_RESIDUALS))
            for name in PHASE_NAMES
        ),
        "event_window_observed_in_every_episode": all(
            episode["exploration_window_start_decision"] is not None for episode in episodes
        ),
        "response_and_nonresponse_contrast_in_every_phase": all(
            any(response_by_phase[name]) and not all(response_by_phase[name])
            for name in PHASE_NAMES
        ),
        "complete_response_transition_traces": complete_response_traces,
        "all_stage_a_values_finite": all(
            episode["finite"] and not episode["numerical_failure"] for episode in episodes
        ),
        "no_stage_a_robot_force_limit": all(
            episode["robot_force_limit_count"] == 0 for episode in episodes
        ),
        "zero_updates_before_stage_a_gate": all(
            row["learner_update_count"] == 0
            for episode in episodes for row in episode["decision_trace"]
        ),
    }
    assert_patient_specific_primary_gates(gates)
    details = {
        "response_in_registered_window_by_phase": response_by_phase,
        "registered_amplitudes_by_phase": amplitudes_by_phase,
    }
    return gates, details


def _prepare_initial_validation_cache() -> dict[str, Any]:
    """Preserve and validate the four completed sessions from a mechanical stop."""
    required = (
        MANIFEST, PHYSICAL_NPZ, PHYSICAL_JSONL, DECISION_NPZ, DECISION_JSONL,
        EVENTS_CSV, EPISODES_CSV, TRAINING_CSV, INVENTORY,
    )
    if REPORT.exists() or CHECKPOINT.exists() or not all(path.exists() for path in required):
        raise FileExistsError("existing artifacts are not the resumable initial-validation set")
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    if inventory.get("counts") != {
        "physical_rows": 5000,
        "decision_rows": 200,
        "episode_rows": 4,
        "training_rows": 0,
        "event_rows": 25,
    }:
        raise RuntimeError("initial-validation cache counts do not match the completed run")
    entries = {Path(row["path"]).resolve(): row for row in inventory["artifacts"]}
    for path in required[:-1]:
        entry = entries.get(path.resolve())
        if entry is None or entry["sha256"] != _sha256(path):
            raise RuntimeError(f"initial-validation artifact hash mismatch: {path.name}")
    old_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (
        old_manifest.get("status") != "mechanical_failure"
        or old_manifest.get("failure_type") != "ValueError"
        or "shape (1,)" not in old_manifest.get("failure_message", "")
        or not old_manifest.get("preflight", {}).get("all_passed")
        or not old_manifest.get("nonformal_smoke", {}).get("all_passed")
    ):
        raise RuntimeError("existing mechanical stop is not the approved resumable failure")
    if CACHE_DIR.exists():
        raise FileExistsError(f"initial-validation cache directory already exists: {CACHE_DIR}")
    CACHE_DIR.mkdir(parents=False)
    copied = []
    for source in required:
        target = CACHE_DIR / source.name
        shutil.copy2(source, target)
        copied.append(
            {
                "source": str(source.resolve()),
                "cached": str(target.resolve()),
                "sha256": _sha256(target),
            }
        )
    cache_record = {
        "created_at": datetime.now().astimezone().isoformat(),
        "role": "immutable valid initial frozen-policy sessions reused after a localized report-only failure",
        "source_inventory_sha256": _sha256(INVENTORY),
        "counts": inventory["counts"],
        "files": copied,
    }
    _write_json(CACHE_DIR / "cache_record.json", cache_record)
    return {
        "manifest": old_manifest,
        "cache_record": cache_record,
        "cache_directory": str(CACHE_DIR.resolve()),
    }


def _load_cached_initial_validation(
    recorder: mechanism.RunRecorder,
) -> list[dict[str, Any]]:
    decision_path = CACHE_DIR / DECISION_JSONL.name
    physical_path = CACHE_DIR / PHYSICAL_JSONL.name
    with gzip.open(decision_path, "rt", encoding="utf-8") as stream:
        decisions = [json.loads(line) for line in stream]
    with gzip.open(physical_path, "rt", encoding="utf-8") as stream:
        physical = [json.loads(line) for line in stream]
    if len(decisions) != 200 or len(physical) != 5000:
        raise RuntimeError("cached initial-validation row counts changed")
    grouped: dict[int, list[dict[str, Any]]] = {}
    for original in decisions:
        start = int(original["physical_trace_start_row"])
        count = int(original["physical_trace_row_count"])
        row = copy.deepcopy(original)
        split = str(row.pop("split"))
        episode_index = int(row.pop("episode_index"))
        cell_key = str(row.pop("cell_key"))
        row.pop("physical_trace_start_row", None)
        row.pop("physical_trace_row_count", None)
        samples = []
        for original_sample in physical[start : start + count]:
            sample = copy.deepcopy(original_sample)
            sample.pop("split", None)
            sample.pop("episode_index", None)
            sample.pop("cell_key", None)
            samples.append(sample)
        row["paper_physical_trace"] = samples
        recorded = recorder.append_decision(
            row,
            split=split,
            episode_index=episode_index,
            cell_key=cell_key,
        )
        if recorded != original:
            raise RuntimeError("cached decision changed while rebuilding combined artifacts")
        grouped.setdefault(episode_index, []).append(recorded)

    episodes = []
    specs = _spec_rows(VALIDATION_SPECS, split="validation")
    for index, spec in enumerate(specs):
        episode_index = 1000 + index
        trace = grouped.get(episode_index, [])
        reset_info = {
            "initial_phase_rad": spec["phase_rad"],
            "raw_observation": {"e_current_m": INITIAL_ERROR_M},
            "training_episode_seed": spec["episode_seed"],
            "training_gaze_source_sequence_index": spec["source_sequence_index"],
            "training_gaze_source_start_index": spec["source_start_index"],
            "episode_initial_ability": ABILITY,
            "training_response_branch": BRANCH,
            "training_response_confirmation_seconds": CONFIRMATION_SECONDS,
            "training_scenario_id": episode_index + 1,
        }
        episode = mechanism._episode_summary(
            episode_index=episode_index,
            reset_info=reset_info,
            trace=trace,
            terminated=False,
            truncated=True,
        )
        episode.update(
            {
                "cell_key": CELL_KEY,
                "phase_name": spec["phase_name"],
                "split": "validation_random_initialization",
                "exploration_registered_residual": None,
                "exploration_window_start_decision": None,
            }
        )
        if not episode["completed_by_time_limit"] or episode["robot_force_limit_count"] != 0:
            raise RuntimeError("cached initial-validation episode failed integrity reconstruction")
        recorder.episodes.append(
            {"split": "validation_random_initialization", **mechanism._compact_episode(episode)}
        )
        episodes.append(episode)
    if [_canonical_provenance(row) for row in episodes] != _expected_validation_provenance():
        raise RuntimeError("cached initial-validation provenance changed")
    return episodes


def _save_checkpoint(
    config: Any,
    learner: ContinuousTaskFirstSAC,
    initial_state: dict[str, Any],
    *,
    status: str,
) -> None:
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "posture-dependent response closed-loop learnability evidence",
            "status": status,
            "model_retained_for_deployment": False,
            "contract_sha256": _sha256(CONTRACT),
            "runner_sha256": _sha256(Path(__file__)),
            "history_steps": HISTORY_STEPS,
            "seeds": {
                "training": TRAIN_SEED,
                "stage_a_scheduler": STAGE_A_SCHEDULER_SEED,
                "stage_a_random": STAGE_A_RANDOM_SEED,
                "stage_b_scheduler": STAGE_B_SCHEDULER_SEED,
            },
            "initial_learner": initial_state,
            "current_learner": learner.state_dict(),
        },
        CHECKPOINT,
    )


def _write_inventory(paths: Iterable[Path], counts: dict[str, int]) -> None:
    _write_json(
        INVENTORY,
        {
            "counts": counts,
            "artifacts": [
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
                for path in paths
                if path.exists()
            ],
        },
    )


def _initial_manifest(preflight_result: dict[str, Any], smoke_result: dict[str, Any]) -> dict[str, Any]:
    return {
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
        "seeds": {
            "training": TRAIN_SEED,
            "stage_a_scheduler": STAGE_A_SCHEDULER_SEED,
            "stage_a_random": STAGE_A_RANDOM_SEED,
            "stage_b_scheduler": STAGE_B_SCHEDULER_SEED,
        },
        "approved_stage_a_schedule": _stage_a_schedule(),
        "approved_stage_b_schedule": _stage_b_schedule(),
        "training_provenance": _spec_rows(TRAIN_SPECS, split="training"),
        "validation_provenance": _spec_rows(VALIDATION_SPECS, split="validation"),
        "preflight": preflight_result,
        "nonformal_smoke": smoke_result,
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }


def _run_validation(
    config: Any,
    learner: ContinuousTaskFirstSAC,
    recorder: mechanism.RunRecorder,
    *,
    split: str,
    episode_base: int,
) -> list[dict[str, Any]]:
    episodes = []
    for index, spec in enumerate(_spec_rows(VALIDATION_SPECS, split="validation")):
        episodes.append(
            _run_episode(
                config=config, learner=learner, recorder=recorder, spec=spec,
                episode_index=episode_base + index, split=split, replay=None,
                exploration=None, deterministic=True,
            )
        )
    return episodes


def _scientific_gates(
    initial: dict[str, Any],
    final: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    comparisons = {}
    phase_improvements = 0
    no_triple_regression = True
    for name in PHASE_NAMES:
        before = initial["by_phase"][name]
        after = final["by_phase"][name]
        return_improved = (
            after["undiscounted_therapeutic_return"]
            > before["undiscounted_therapeutic_return"]
        )
        phase_improvements += int(return_improved)
        tracking_improved = bool(
            after["normalized_excess_error_area_seconds"]
            < before["normalized_excess_error_area_seconds"]
            or after["qualified_fraction"] > before["qualified_fraction"]
            or (
                after["recovery_time_seconds"] is not None
                and before["recovery_time_seconds"] is not None
                and after["recovery_time_seconds"] < before["recovery_time_seconds"]
            )
        )
        triple = bool(
            after["effective_patient_task_support_n"]
            < before["effective_patient_task_support_n"]
            and after["effective_robot_task_support_n"]
            > before["effective_robot_task_support_n"]
            and not tracking_improved
        )
        no_triple_regression &= not triple
        comparisons[name] = {
            "return_change": float(
                after["undiscounted_therapeutic_return"]
                - before["undiscounted_therapeutic_return"]
            ),
            "patient_support_change_n": float(
                after["effective_patient_task_support_n"]
                - before["effective_patient_task_support_n"]
            ),
            "robot_support_change_n": float(
                after["effective_robot_task_support_n"]
                - before["effective_robot_task_support_n"]
            ),
            "normalized_excess_area_change_seconds": float(
                after["normalized_excess_error_area_seconds"]
                - before["normalized_excess_error_area_seconds"]
            ),
            "tracking_improved": tracking_improved,
            "triple_regression": triple,
        }
    initial_mean = initial["aggregate"][
        "equal_weight_mean_undiscounted_therapeutic_return"
    ]
    final_mean = final["aggregate"][
        "equal_weight_mean_undiscounted_therapeutic_return"
    ]
    gates = {
        "equal_phase_mean_therapeutic_return_improved": final_mean > initial_mean,
        "at_least_three_phases_improved": phase_improvements >= 3,
        "no_phase_patient_robot_tracking_triple_regression": no_triple_regression,
        "all_final_sessions_recover_and_continue_closed_loop": all(
            row["recovered"] and row["decision_count"] == 50
            for row in final["episodes"]
        ),
    }
    assert_patient_specific_primary_gates(gates)
    return gates, {
        "initial_equal_phase_return": initial_mean,
        "final_equal_phase_return": final_mean,
        "equal_phase_return_change": float(final_mean - initial_mean),
        "phase_improvement_count": phase_improvements,
        "by_phase": comparisons,
    }


def run() -> dict[str, Any]:
    _configure_recorder_paths()
    existing = [str(path) for path in ARTIFACT_PATHS if path.exists()]
    resume = _prepare_initial_validation_cache() if existing else None
    if resume is None:
        preflight_result = preflight()
        if not preflight_result["all_passed"]:
            raise RuntimeError("zero-step preflight failed before formal collection")
        config = k30._temporary_k30_config()
        smoke_result = smoke(config)
        if not smoke_result["all_passed"]:
            raise RuntimeError("nonformal recorder smoke failed before formal collection")
    else:
        preflight_result = resume["manifest"]["preflight"]
        smoke_result = resume["manifest"]["nonformal_smoke"]
        config = k30._temporary_k30_config()

    torch.set_num_threads(1)
    started = time.perf_counter()
    manifest = _initial_manifest(preflight_result, smoke_result)
    if resume is not None:
        manifest["resumed_initial_validation"] = {
            "cache_directory": resume["cache_directory"],
            "cache_record": resume["cache_record"],
            "reason": "reuse four valid completed sessions after correcting only the 41-action diagnostic mapping",
        }
    _write_json(MANIFEST, manifest)
    recorder = mechanism.RunRecorder()
    _extend_recorder(recorder)
    learner: ContinuousTaskFirstSAC | None = None
    initial_state: dict[str, Any] | None = None
    all_episodes: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    report: dict[str, Any] | None = None
    try:
        observation_dim = preflight_result["training_source_map"][0]["observation_dim"]
        learner = _new_learner(config, observation_dim)
        initial_state = copy.deepcopy(learner.state_dict())

        initial_validation_episodes = (
            _load_cached_initial_validation(recorder)
            if resume is not None
            else _run_validation(
                config, learner, recorder,
                split="validation_random_initialization", episode_base=1000,
            )
        )
        all_episodes.extend(initial_validation_episodes)
        initial_outcomes = _aggregate_outcomes(initial_validation_episodes)
        initial_critic_scan = _critic_action_scan(learner, initial_validation_episodes)

        replays = [
            EqualCellContinuousReplay(
                observation_dim, HISTORY_STEPS, (CELL_KEY,),
                capacity=REPLAY_CAPACITY,
                seed=int(np.random.SeedSequence([TRAIN_SEED, phase_index]).generate_state(1)[0]),
            )
            for phase_index in range(4)
        ]
        stage_a_episodes = []
        training_specs = _spec_rows(TRAIN_SPECS, split="training")
        for schedule in _stage_a_schedule():
            phase_index = int(schedule["phase_index"])
            exploration = RegisteredExploration(
                schedule["registered_residual"], schedule["post_window_residuals"]
            )
            episode = _run_episode(
                config=config, learner=learner, recorder=recorder,
                spec=training_specs[phase_index],
                episode_index=int(schedule["episode_index"]), split="stage_a_training",
                replay=replays[phase_index], exploration=exploration,
                deterministic=False,
            )
            stage_a_episodes.append(episode)
            all_episodes.append(episode)

        stage_a_gates, stage_a_details = _stage_a_gates(stage_a_episodes)
        stage_a_passed = all(stage_a_gates.values())
        if not stage_a_passed:
            _save_checkpoint(
                config, learner, initial_state,
                status="stopped_stage_a_scientific_failure",
            )
            report = {
                "project": "V10",
                "created_at": datetime.now().astimezone().isoformat(),
                "status": "stopped_stage_a_scientific_failure",
                "scope": "posture-dependent response closed-loop learnability",
                "contract": str(CONTRACT.resolve()),
                "contract_sha256": _sha256(CONTRACT),
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "preflight": preflight_result,
                "nonformal_smoke": smoke_result,
                "resumed_initial_validation": (
                    resume["cache_record"] if resume is not None else None
                ),
                "initial_validation": initial_outcomes,
                "initial_critic_diagnostic": initial_critic_scan,
                "stage_a": {
                    "episode_count": len(stage_a_episodes),
                    "gates": stage_a_gates,
                    "details": stage_a_details,
                    "episodes": [mechanism._compact_episode(row) for row in stage_a_episodes],
                },
                "failed_stage_a_gates": [name for name, passed in stage_a_gates.items() if not passed],
                "joint_update_count": learner.update_count,
                "all_gates_passed": False,
                "model_retained_for_deployment": False,
                "next_step_policy": "stop at exploration coverage; do not change seeds, actions, patient, or budget automatically",
                "runtime_seconds": float(time.perf_counter() - started),
            }
        else:
            sampled_counts: Counter[str] = Counter()
            update_rows.extend(
                _perform_updates(
                    learner, replays, recorder, count=32,
                    after_episode_index=15, update_stage="post_stage_a",
                    sampled_counts=sampled_counts,
                )
            )
            stage_b_episodes = []
            for cycle in range(6):
                cycle_rows = [
                    row for row in _stage_b_schedule() if row["cycle_index"] == cycle
                ]
                for schedule in cycle_rows:
                    phase_index = int(schedule["phase_index"])
                    episode = _run_episode(
                        config=config, learner=learner, recorder=recorder,
                        spec=training_specs[phase_index],
                        episode_index=int(schedule["episode_index"]),
                        split="stage_b_actor_training", replay=replays[phase_index],
                        exploration=None, deterministic=False,
                    )
                    stage_b_episodes.append(episode)
                    all_episodes.append(episode)
                update_rows.extend(
                    _perform_updates(
                        learner, replays, recorder, count=128,
                        after_episode_index=int(cycle_rows[-1]["episode_index"]),
                        update_stage=f"stage_b_cycle_{cycle}",
                        sampled_counts=sampled_counts,
                    )
                )

            final_validation_episodes = _run_validation(
                config, learner, recorder,
                split="validation_final_frozen", episode_base=2000,
            )
            all_episodes.extend(final_validation_episodes)
            final_outcomes = _aggregate_outcomes(final_validation_episodes)
            final_critic_scan = _critic_action_scan(learner, final_validation_episodes)
            scientific_gates, scientific_comparison = _scientific_gates(
                initial_outcomes, final_outcomes
            )
            training_episodes = stage_a_episodes + stage_b_episodes
            phase_episode_counts = Counter(row["phase_name"] for row in training_episodes)
            reference = _reference_payload()
            validation_provenance = [
                _canonical_provenance(row) for row in final_validation_episodes
            ]
            structure_gates = {
                "exact_forty_complete_training_episodes": len(training_episodes) == 40
                and all(row["completed_by_time_limit"] for row in training_episodes),
                "exact_two_thousand_training_decisions": sum(
                    row["decision_count"] for row in training_episodes
                ) == 2000,
                "exact_fifty_thousand_training_physical_samples": sum(
                    row["physical_step_count"] for row in training_episodes
                ) == 50000,
                "ten_training_episodes_per_phase": phase_episode_counts
                == Counter({name: 10 for name in PHASE_NAMES}),
                "stage_b_all_actions_from_stochastic_actor_and_supervisor": all(
                    not row["selection_mode"].startswith("stage_a_")
                    for episode in stage_b_episodes for row in episode["decision_trace"]
                ),
                "exact_eight_hundred_joint_updates": learner.update_count == EXPECTED_UPDATES,
                "every_update_samples_sixteen_histories_per_phase": all(
                    sampled_counts[name] == EXPECTED_UPDATES * PER_PHASE_BATCH
                    for name in PHASE_NAMES
                ),
                "replay_has_five_hundred_transitions_per_phase": all(
                    len(replay) == 500 for replay in replays
                ),
                "all_training_and_validation_values_finite": all(
                    row["finite"] and not row["numerical_failure"] for row in all_episodes
                ) and all(row["all_finite"] for row in update_rows),
                "no_robot_force_limit": all(
                    row["robot_force_limit_count"] == 0 for row in all_episodes
                ),
                "full_ordered_artifact_counts": recorder.decision_count == 2400
                and recorder.physical_count == 60000,
                "final_validation_provenance_exact": validation_provenance
                == _expected_validation_provenance(),
            }
            assert_patient_specific_primary_gates({**structure_gates, **scientific_gates})
            passed = all(structure_gates.values()) and all(scientific_gates.values())
            _save_checkpoint(
                config, learner, initial_state,
                status=(
                    "posture_dependent_response_learnability_passed"
                    if passed else "posture_dependent_response_learnability_failed"
                ),
            )
            report = {
                "project": "V10",
                "created_at": datetime.now().astimezone().isoformat(),
                "status": "passed" if passed else "stopped_scientific_failure",
                "scope": "posture-dependent response closed-loop learnability",
                "contract": str(CONTRACT.resolve()),
                "contract_sha256": _sha256(CONTRACT),
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "preflight": preflight_result,
                "nonformal_smoke": smoke_result,
                "resumed_initial_validation": (
                    resume["cache_record"] if resume is not None else None
                ),
                "stage_a": {
                    "episode_count": len(stage_a_episodes),
                    "gates": stage_a_gates,
                    "details": stage_a_details,
                    "episodes": [mechanism._compact_episode(row) for row in stage_a_episodes],
                },
                "training": {
                    "episode_count": len(training_episodes),
                    "decision_count": sum(row["decision_count"] for row in training_episodes),
                    "physical_sample_count": sum(row["physical_step_count"] for row in training_episodes),
                    "joint_update_count": learner.update_count,
                    "phase_episode_counts": dict(phase_episode_counts),
                    "phase_replay_transition_counts": {
                        name: len(replays[index]) for index, name in enumerate(PHASE_NAMES)
                    },
                    "phase_replay_sample_counts": dict(sampled_counts),
                    "final_update": update_rows[-1],
                    "episodes": [mechanism._compact_episode(row) for row in training_episodes],
                },
                "validation": {
                    "random_initialization": initial_outcomes,
                    "final_frozen": final_outcomes,
                    "fixed_k30_reused": reference["fixed_k30"],
                    "rule_aan_reused": reference["rule_aan"],
                    "provenance": validation_provenance,
                },
                "critic_diagnostics": {
                    "random_initialization": initial_critic_scan,
                    "final_frozen": final_critic_scan,
                },
                "reference_provenance": reference,
                "structure_gates": structure_gates,
                "scientific_gates": scientific_gates,
                "scientific_comparison": scientific_comparison,
                "all_stage_a_gates_passed": stage_a_passed,
                "all_structure_gates_passed": all(structure_gates.values()),
                "all_scientific_gates_passed": all(scientific_gates.values()),
                "all_gates_passed": passed,
                "model_retained_for_deployment": False,
                "next_step_policy": (
                    "separately design the next shared-policy behavior-process expansion"
                    if passed else "stop; do not add episodes, switch algorithm, or change the patient"
                ),
                "runtime_seconds": float(time.perf_counter() - started),
            }
        _write_json(REPORT, report)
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
        boundary._dedupe_response_events(recorder)
        recorder.close()
        if REPORT.exists():
            final_report = json.loads(REPORT.read_text(encoding="utf-8"))
            manifest.update(
                {
                    "status": final_report["status"],
                    "ended_at": datetime.now().astimezone().isoformat(),
                    "runtime_seconds": float(time.perf_counter() - started),
                    "all_gates_passed": bool(final_report.get("all_gates_passed", False)),
                }
            )
            _write_json(MANIFEST, manifest)
        inventory_paths = [
                REPORT, CHECKPOINT, MANIFEST, PHYSICAL_NPZ, PHYSICAL_JSONL,
                DECISION_NPZ, DECISION_JSONL, EVENTS_CSV, EPISODES_CSV,
                TRAINING_CSV,
            ]
        if CACHE_DIR.exists():
            inventory_paths.extend(path for path in CACHE_DIR.iterdir() if path.is_file())
        _write_inventory(
            inventory_paths,
            {
                "physical_rows": recorder.physical_count,
                "decision_rows": recorder.decision_count,
                "episode_rows": len(recorder.episodes),
                "training_rows": len(recorder.training),
                "event_rows": len(recorder.events),
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight()
        print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))
        return 0 if result["all_passed"] else 2
    if args.smoke_only:
        preflight_result = preflight()
        if not preflight_result["all_passed"]:
            print(json.dumps(preflight_result, ensure_ascii=False, indent=2, default=_json_default))
            return 2
        result = smoke(k30._temporary_k30_config())
        print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))
        return 0 if result["all_passed"] else 2
    result = run()
    print(
        json.dumps(
            {
                "status": result["status"],
                "all_gates_passed": result["all_gates_passed"],
                "failed_stage_a_gates": result.get("failed_stage_a_gates", []),
                "failed_structure_gates": [
                    name for name, passed in result.get("structure_gates", {}).items() if not passed
                ],
                "failed_scientific_gates": [
                    name for name, passed in result.get("scientific_gates", {}).items() if not passed
                ],
                "report": str(REPORT.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
