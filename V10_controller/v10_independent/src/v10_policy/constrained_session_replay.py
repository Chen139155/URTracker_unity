"""Constrained complete-session replay for delayed patient responses."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.behavior import BEHAVIOR_PROFILE_NAMES
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv

from .complete_session import DECISION_INTERVAL_SECONDS, decision_repeat_steps
from .replay_testbench import (
    GAZE_GRADES,
    JOINT_STATE_NAMES,
    ReplayScenario,
    ReplayTestbench,
    _joint_state_code,
    _sampling_weights,
)


CONSTRAINED_REPLAY_PROFILE = "stable_action_response_windows_2p0s_v1"
LOCK_REASON_NAMES = (
    "initial_action",
    "minimum_hold",
    "gaze_abnormal",
    "gaze_recovery",
    "participation_response",
    "free_change",
    "fixed_reference",
)


@dataclass(frozen=True)
class ConstrainedActionDecision:
    action: np.ndarray
    proposal: np.ndarray
    run_id: int
    lock_reason: str
    action_changed: bool
    proposal_deferred: bool
    gaze_event_started: bool
    gaze_event_recovered: bool
    participation_changed: bool


class ConstrainedActionScheduler:
    """Hold commands while gaze and participation responses unfold."""

    def __init__(
        self,
        proposals: np.ndarray,
        *,
        minimum_hold_blocks: int,
        gaze_recovery_hold_blocks: int,
        participation_response_hold_blocks: int,
    ) -> None:
        values = np.asarray(proposals, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("action proposals must be a non-empty 2-D array")
        if min(
            minimum_hold_blocks,
            gaze_recovery_hold_blocks,
            participation_response_hold_blocks,
        ) <= 0:
            raise ValueError("all action-hold lengths must be positive")
        self.proposals = values
        self.minimum_hold_blocks = int(minimum_hold_blocks)
        self.gaze_recovery_hold_blocks = int(gaze_recovery_hold_blocks)
        self.participation_response_hold_blocks = int(
            participation_response_hold_blocks
        )
        self._proposal_cursor = -1
        self._current_action: np.ndarray | None = None
        self._run_id = -1
        self._run_blocks = 0
        self._previous_gaze_abnormal: bool | None = None
        self._previous_participation: str | None = None
        self._gaze_recovery_remaining = 0
        self._participation_response_remaining = 0

    def _next_distinct_proposal(self) -> tuple[np.ndarray, int]:
        for offset in range(1, len(self.proposals) + 1):
            index = (self._proposal_cursor + offset) % len(self.proposals)
            candidate = self.proposals[index]
            if self._current_action is None or not np.allclose(
                candidate, self._current_action, rtol=0.0, atol=1e-7
            ):
                return candidate.copy(), index
        return self.proposals[self._proposal_cursor].copy(), self._proposal_cursor

    def decide(
        self,
        *,
        participation_state: str,
        gaze_grade: str,
    ) -> ConstrainedActionDecision:
        if participation_state not in {"high", "low"}:
            raise ValueError(f"unknown participation state: {participation_state}")
        if gaze_grade not in GAZE_GRADES:
            raise ValueError(f"unknown gaze grade: {gaze_grade}")

        gaze_abnormal = gaze_grade != "normal"
        gaze_started = bool(
            self._previous_gaze_abnormal is False and gaze_abnormal
        )
        gaze_recovered = bool(
            self._previous_gaze_abnormal is True and not gaze_abnormal
        )
        participation_changed = bool(
            self._previous_participation is not None
            and participation_state != self._previous_participation
        )
        if gaze_recovered:
            self._gaze_recovery_remaining = self.gaze_recovery_hold_blocks
        if participation_changed:
            self._participation_response_remaining = (
                self.participation_response_hold_blocks
            )

        proposal, proposal_index = self._next_distinct_proposal()
        if self._current_action is None:
            lock_reason = "initial_action"
            action_changed = False
            proposal_deferred = False
            self._current_action = proposal.copy()
            self._proposal_cursor = proposal_index
            self._run_id = 0
            self._run_blocks = 1
        else:
            if gaze_abnormal:
                lock_reason = "gaze_abnormal"
            elif self._gaze_recovery_remaining > 0:
                lock_reason = "gaze_recovery"
            elif self._participation_response_remaining > 0:
                lock_reason = "participation_response"
            elif self._run_blocks < self.minimum_hold_blocks:
                lock_reason = "minimum_hold"
            else:
                lock_reason = "free_change"

            can_change = lock_reason == "free_change"
            if can_change:
                self._current_action = proposal.copy()
                self._proposal_cursor = proposal_index
                self._run_id += 1
                self._run_blocks = 1
                action_changed = True
                proposal_deferred = False
            else:
                self._run_blocks += 1
                action_changed = False
                proposal_deferred = bool(
                    self._run_blocks > self.minimum_hold_blocks
                    and lock_reason
                    in {
                        "gaze_abnormal",
                        "gaze_recovery",
                        "participation_response",
                    }
                )

        if self._gaze_recovery_remaining > 0:
            self._gaze_recovery_remaining -= 1
        if self._participation_response_remaining > 0:
            self._participation_response_remaining -= 1
        self._previous_gaze_abnormal = gaze_abnormal
        self._previous_participation = participation_state
        return ConstrainedActionDecision(
            action=self._current_action.copy(),
            proposal=proposal,
            run_id=self._run_id,
            lock_reason=lock_reason,
            action_changed=action_changed,
            proposal_deferred=proposal_deferred,
            gaze_event_started=gaze_started,
            gaze_event_recovered=gaze_recovered,
            participation_changed=participation_changed,
        )


class FixedReferenceActionScheduler:
    """Keep zero residual unchanged throughout a complete session."""

    def __init__(self, action: np.ndarray) -> None:
        value = np.asarray(action, dtype=np.float32)
        if value.ndim != 1:
            raise ValueError("fixed reference action must be one-dimensional")
        self.action = value
        self._previous_gaze_abnormal: bool | None = None
        self._previous_participation: str | None = None

    def decide(
        self,
        *,
        participation_state: str,
        gaze_grade: str,
    ) -> ConstrainedActionDecision:
        if participation_state not in {"high", "low"}:
            raise ValueError(f"unknown participation state: {participation_state}")
        if gaze_grade not in GAZE_GRADES:
            raise ValueError(f"unknown gaze grade: {gaze_grade}")
        gaze_abnormal = gaze_grade != "normal"
        gaze_started = bool(
            self._previous_gaze_abnormal is False and gaze_abnormal
        )
        gaze_recovered = bool(
            self._previous_gaze_abnormal is True and not gaze_abnormal
        )
        participation_changed = bool(
            self._previous_participation is not None
            and participation_state != self._previous_participation
        )
        self._previous_gaze_abnormal = gaze_abnormal
        self._previous_participation = participation_state
        return ConstrainedActionDecision(
            action=self.action.copy(),
            proposal=self.action.copy(),
            run_id=0,
            lock_reason="fixed_reference",
            action_changed=False,
            proposal_deferred=False,
            gaze_event_started=gaze_started,
            gaze_event_recovered=gaze_recovered,
            participation_changed=participation_changed,
        )


def build_balanced_action_proposals(
    env: V10AssistEnv,
    *,
    seed: int,
    proposal_count: int,
) -> np.ndarray:
    """Build run-level proposals with the existing 70/30 grid/interior mix."""

    if proposal_count <= 0:
        raise ValueError("proposal count must be positive")
    rng = np.random.default_rng(seed)
    residual_grid = np.asarray(
        env.action_contract.calibration_residual_grid, dtype=np.float64
    )
    grid_count = max(
        min(len(residual_grid), proposal_count),
        int(np.floor(0.70 * proposal_count)),
    )
    grid_count = min(grid_count, proposal_count)
    grid_values: list[float] = []
    while len(grid_values) < grid_count:
        grid_values.extend(rng.permutation(residual_grid).tolist())
    interior_count = proposal_count - grid_count
    interior_normalized = rng.uniform(-0.85, 0.85, size=interior_count)
    interior_residual = [
        float(env.action_contract.normalized_to_residual([value])[0])
        for value in interior_normalized
    ]
    residual = np.asarray(
        grid_values[:grid_count] + interior_residual, dtype=np.float64
    )
    rng.shuffle(residual)
    return np.asarray(
        [env.action_contract.residual_to_normalized([value]) for value in residual],
        dtype=np.float32,
    )


def build_cyclic_grid_action_proposals(
    env: V10AssistEnv,
    *,
    seed: int,
    proposal_count: int,
    rotation: int,
) -> np.ndarray:
    """Rotate one shared grid order across matched complete episodes."""

    if proposal_count <= 0:
        raise ValueError("proposal count must be positive")
    residual_grid = np.asarray(
        env.action_contract.calibration_residual_grid, dtype=np.float64
    )
    if rotation < 0 or rotation >= len(residual_grid):
        raise ValueError("cyclic-grid rotation is outside the action grid")
    base_order = np.random.default_rng(seed).permutation(residual_grid)
    positions = (
        np.arange(proposal_count, dtype=np.int64) + int(rotation)
    ) % len(base_order)
    residual = base_order[positions]
    return np.asarray(
        [env.action_contract.residual_to_normalized([value]) for value in residual],
        dtype=np.float32,
    )


def build_transition_balanced_grid_action_proposals(
    env: V10AssistEnv,
    *,
    seed: int,
    proposal_count: int,
    schedule_row: int,
) -> np.ndarray:
    """Balance action successors across matched complete-session rows."""

    if proposal_count <= 0:
        raise ValueError("proposal count must be positive")
    residual_grid = np.asarray(
        env.action_contract.calibration_residual_grid, dtype=np.float64
    )
    action_count = len(residual_grid)
    if schedule_row < 0 or schedule_row >= action_count:
        raise ValueError("transition-balanced row is outside the action grid")

    rng = np.random.default_rng(seed)
    ordered_grid = rng.permutation(residual_grid)
    shifts: list[int] = []
    while len(shifts) < proposal_count - 1:
        shifts.extend(rng.permutation(np.arange(1, action_count)).tolist())

    indices = [int(schedule_row)]
    for shift in shifts[: proposal_count - 1]:
        indices.append((indices[-1] + int(shift)) % action_count)
    residual = ordered_grid[np.asarray(indices, dtype=np.int64)]
    return np.asarray(
        [env.action_contract.residual_to_normalized([value]) for value in residual],
        dtype=np.float32,
    )


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gaze_grade(env: V10AssistEnv, info: dict[str, Any]) -> str:
    return str(info.get("gaze_attention_state", env.last_gaze_sample.attention_state))


def _gaze_relative_error(env: V10AssistEnv, info: dict[str, Any]) -> float:
    return float(
        info.get("gaze_motor_input_relative_error", env.last_gaze_sample.relative_error)
    )


def collect_constrained_session_replay(
    config: V10EnvConfig,
    scenarios: Sequence[ReplayScenario],
    *,
    split_name: str,
    allowed_gaze_trials: set[int] | None,
    config_path: str | Path | None = None,
    fixed_reference: bool = False,
    cyclic_grid_rotations: Sequence[int] | None = None,
    transition_balanced_grid_rows: Sequence[int] | None = None,
    base_scenario_ids: Sequence[int] | None = None,
    additional_provenance_paths: Sequence[str | Path] = (),
    include_reward_components: bool = False,
) -> ReplayTestbench:
    """Collect complete 25 s sessions with auditable stable-action windows."""

    if not scenarios:
        raise ValueError("at least one replay scenario is required")
    matched_cyclic = cyclic_grid_rotations is not None
    matched_transition_balanced = transition_balanced_grid_rows is not None
    if matched_cyclic and matched_transition_balanced:
        raise ValueError("cyclic and transition-balanced grid modes are exclusive")
    matched_grid = matched_cyclic or matched_transition_balanced
    if matched_cyclic:
        if fixed_reference:
            raise ValueError("fixed reference and cyclic-grid modes are exclusive")
        if len(cyclic_grid_rotations) != len(scenarios):
            raise ValueError("one cyclic-grid rotation is required per episode")
        if base_scenario_ids is None or len(base_scenario_ids) != len(scenarios):
            raise ValueError("one base scenario id is required per matched episode")
    elif matched_transition_balanced:
        if fixed_reference:
            raise ValueError(
                "fixed reference and transition-balanced grid modes are exclusive"
            )
        if len(transition_balanced_grid_rows) != len(scenarios):
            raise ValueError(
                "one transition-balanced grid row is required per episode"
            )
        if base_scenario_ids is None or len(base_scenario_ids) != len(scenarios):
            raise ValueError("one base scenario id is required per matched episode")
    elif base_scenario_ids is not None:
        raise ValueError("base scenario ids require matched-grid collection")
    repeat_steps = decision_repeat_steps(config)
    decision_count = config.max_steps // repeat_steps
    hold_blocks = int(np.ceil(2.0 / DECISION_INTERVAL_SECONDS))
    record_names = (
        "observations", "commanded_actions", "actions", "residual_actions",
        "rewards", "next_observations", "terminated", "truncated", "dones",
        "episode_ids", "step_indices", "time_seconds", "scenario_ids",
        "group_ids", "seeds", "abilities", "behavior_profile_codes",
        "participation_low", "recruitment_fractions", "gaze_grade_codes",
        "gaze_relative_errors", "patient_active_force_n",
        "patient_passive_force_n", "robot_force_n", "tracking_errors_m",
        "capacity_limited", "challenge_recovery_occurred",
        "robot_force_limited", "numerical_failure", "action_boundary",
        "joint_state_codes", "block_outer_step_count",
        "block_discount_to_next_state", "block_target_reached",
        "action_run_ids", "action_lock_reason_codes", "action_changed",
        "action_proposals", "action_proposal_deferred",
        "gaze_event_started", "gaze_event_recovered",
        "participation_changed", "collection_stratum_codes",
    )
    if matched_cyclic:
        record_names += ("base_scenario_ids", "action_schedule_rotations")
    elif matched_transition_balanced:
        record_names += ("base_scenario_ids", "action_schedule_rows")
    if include_reward_components:
        record_names += (
            "r_tracking",
            "r_robot_contribution",
            "r_action_smoothness",
        )
    records: dict[str, list[Any]] = {name: [] for name in record_names}
    episode_record_names = (
        "episode_ids", "scenario_ids", "group_ids", "seeds", "abilities",
        "behavior_profile_codes", "low_recruitment_fractions",
        "initial_phases_rad", "trajectory_periods_seconds",
        "gaze_source_sequence_indices", "gaze_source_start_indices",
        "collection_stratum_codes",
    )
    if matched_cyclic:
        episode_record_names += ("base_scenario_ids", "action_schedule_rotations")
    elif matched_transition_balanced:
        episode_record_names += ("base_scenario_ids", "action_schedule_rows")
    episode_records: dict[str, list[Any]] = {
        name: []
        for name in episode_record_names
    }
    profile_codes = {name: i for i, name in enumerate(BEHAVIOR_PROFILE_NAMES)}
    grade_codes = {name: i for i, name in enumerate(GAZE_GRADES)}
    reason_codes = {name: i for i, name in enumerate(LOCK_REASON_NAMES)}
    micro_discounts = config.reward_discount_gamma ** np.arange(repeat_steps)

    for episode_id, scenario in enumerate(scenarios):
        selected_seed = scenario.seed
        attempts = 0
        while True:
            env = V10AssistEnv(config, seed=selected_seed)
            observation, info = env.reset(
                seed=selected_seed,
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
            if allowed_gaze_trials is None or (
                env.gaze.source_sequence_index in allowed_gaze_trials
            ):
                break
            env.close()
            attempts += 1
            if attempts >= 10_000:
                raise RuntimeError("could not select a gaze trial for split")
            selected_seed += 1_000_003

        if fixed_reference:
            scheduler = FixedReferenceActionScheduler(
                env.action_contract.residual_to_normalized([0.0])
            )
        else:
            proposal_count = int(np.ceil(decision_count / hold_blocks))
            if matched_cyclic:
                proposals = build_cyclic_grid_action_proposals(
                    env,
                    seed=scenario.seed + 97,
                    proposal_count=proposal_count,
                    rotation=int(cyclic_grid_rotations[episode_id]),
                )
            elif matched_transition_balanced:
                proposals = build_transition_balanced_grid_action_proposals(
                    env,
                    seed=scenario.seed + 97,
                    proposal_count=proposal_count,
                    schedule_row=int(transition_balanced_grid_rows[episode_id]),
                )
            else:
                proposals = build_balanced_action_proposals(
                    env, seed=scenario.seed + 97, proposal_count=proposal_count
                )
            scheduler = ConstrainedActionScheduler(
                proposals,
                minimum_hold_blocks=hold_blocks,
                gaze_recovery_hold_blocks=hold_blocks,
                participation_response_hold_blocks=hold_blocks,
            )
        metadata = {
            "episode_ids": episode_id,
            "scenario_ids": scenario.scenario_id,
            "group_ids": scenario.group_id,
            "seeds": selected_seed,
            "abilities": scenario.ability,
            "behavior_profile_codes": profile_codes[scenario.behavior_profile],
            "low_recruitment_fractions": scenario.low_recruitment_fraction,
            "initial_phases_rad": scenario.initial_phase_rad,
            "trajectory_periods_seconds": scenario.trajectory_period_seconds,
            "gaze_source_sequence_indices": env.gaze.source_sequence_index,
            "gaze_source_start_indices": env.gaze.source_start_index,
            "collection_stratum_codes": int(fixed_reference),
        }
        if matched_cyclic:
            metadata["base_scenario_ids"] = int(base_scenario_ids[episode_id])
            metadata["action_schedule_rotations"] = int(
                cyclic_grid_rotations[episode_id]
            )
        elif matched_transition_balanced:
            metadata["base_scenario_ids"] = int(base_scenario_ids[episode_id])
            metadata["action_schedule_rows"] = int(
                transition_balanced_grid_rows[episode_id]
            )
        for name, value in metadata.items():
            episode_records[name].append(value)

        for block_index in range(decision_count):
            start_participation = str(info["participation_state"])
            start_gaze_grade = _gaze_grade(env, info)
            start_gaze_relative_error = _gaze_relative_error(env, info)
            decision = scheduler.decide(
                participation_state=start_participation,
                gaze_grade=start_gaze_grade,
            )
            start_observation = np.asarray(observation, dtype=np.float32)
            start_time = float(env.time_seconds)
            block_rewards: list[float] = []
            block_reward_components: dict[str, list[float]] = {
                "r_tracking": [],
                "r_robot_contribution": [],
                "r_action_smoothness": [],
            }
            active_forces: list[np.ndarray] = []
            passive_forces: list[np.ndarray] = []
            robot_forces: list[np.ndarray] = []
            tracking_errors: list[float] = []
            capacity_limited = False
            challenge_recovery = False
            robot_force_limited = False
            numerical_failure = False
            terminated = False
            truncated = False
            next_info = info
            for _ in range(repeat_steps):
                observation, reward, terminated, truncated, next_info = env.step(
                    decision.action
                )
                block_rewards.append(float(reward))
                if include_reward_components:
                    for name in block_reward_components:
                        block_reward_components[name].append(float(next_info[name]))
                active_forces.append(np.asarray(
                    next_info["patient_active_endpoint_force_n"], dtype=np.float32
                ))
                passive_forces.append(np.asarray(
                    next_info["patient_passive_endpoint_force_n"], dtype=np.float32
                ))
                robot_forces.append(np.asarray(
                    next_info["robot_command_force_n"], dtype=np.float32
                ))
                tracking_errors.append(float(
                    next_info["raw_observation"]["e_current_m"]
                ))
                capacity_limited |= bool(next_info["patient_capacity_limited"])
                challenge_recovery |= bool(
                    next_info["patient_challenge_recovery_occurred"]
                )
                robot_force_limited |= bool(next_info["robot_force_limited"])
                numerical_failure |= bool(terminated)
                if terminated or truncated:
                    break

            executed_action = np.asarray(
                next_info["normalized_policy_action"], dtype=np.float32
            )
            residual_action = np.asarray(next_info["policy_action"], dtype=np.float32)
            records["observations"].append(start_observation)
            records["commanded_actions"].append(decision.action)
            records["actions"].append(executed_action)
            records["residual_actions"].append(residual_action)
            records["rewards"].append(float(np.sum(
                micro_discounts[: len(block_rewards)] * block_rewards
            )))
            if include_reward_components:
                for name, values in block_reward_components.items():
                    records[name].append(float(np.sum(
                        micro_discounts[: len(values)] * values
                    )))
            records["next_observations"].append(
                np.asarray(observation, dtype=np.float32)
            )
            records["terminated"].append(terminated)
            records["truncated"].append(truncated)
            records["dones"].append(terminated or truncated)
            records["episode_ids"].append(episode_id)
            records["step_indices"].append(block_index)
            records["time_seconds"].append(start_time)
            records["scenario_ids"].append(scenario.scenario_id)
            records["group_ids"].append(scenario.group_id)
            records["seeds"].append(selected_seed)
            records["abilities"].append(scenario.ability)
            records["behavior_profile_codes"].append(
                profile_codes[scenario.behavior_profile]
            )
            records["participation_low"].append(start_participation == "low")
            records["recruitment_fractions"].append(float(
                info.get(
                    "patient_recruitment_fraction",
                    1.0 if start_participation == "high" else scenario.low_recruitment_fraction,
                )
            ))
            records["gaze_grade_codes"].append(grade_codes[start_gaze_grade])
            records["gaze_relative_errors"].append(
                start_gaze_relative_error
            )
            records["patient_active_force_n"].append(np.mean(active_forces, axis=0))
            records["patient_passive_force_n"].append(np.mean(passive_forces, axis=0))
            records["robot_force_n"].append(np.mean(robot_forces, axis=0))
            records["tracking_errors_m"].append(float(np.mean(tracking_errors)))
            records["capacity_limited"].append(capacity_limited)
            records["challenge_recovery_occurred"].append(challenge_recovery)
            records["robot_force_limited"].append(robot_force_limited)
            records["numerical_failure"].append(numerical_failure)
            records["action_boundary"].append(bool(
                np.any(np.abs(decision.action) >= 0.99)
            ))
            records["joint_state_codes"].append(
                _joint_state_code(start_participation, start_gaze_grade)
            )
            records["block_outer_step_count"].append(len(block_rewards))
            records["block_discount_to_next_state"].append(
                config.reward_discount_gamma ** len(block_rewards)
            )
            records["block_target_reached"].append(bool(np.allclose(
                executed_action, decision.action, rtol=0.0, atol=1e-6
            )))
            records["action_run_ids"].append(decision.run_id)
            records["action_lock_reason_codes"].append(
                reason_codes[decision.lock_reason]
            )
            records["action_changed"].append(decision.action_changed)
            records["action_proposals"].append(decision.proposal)
            records["action_proposal_deferred"].append(
                decision.proposal_deferred
            )
            records["gaze_event_started"].append(decision.gaze_event_started)
            records["gaze_event_recovered"].append(decision.gaze_event_recovered)
            records["participation_changed"].append(
                decision.participation_changed
            )
            records["collection_stratum_codes"].append(int(fixed_reference))
            if matched_cyclic:
                records["base_scenario_ids"].append(
                    int(base_scenario_ids[episode_id])
                )
                records["action_schedule_rotations"].append(
                    int(cyclic_grid_rotations[episode_id])
                )
            elif matched_transition_balanced:
                records["base_scenario_ids"].append(
                    int(base_scenario_ids[episode_id])
                )
                records["action_schedule_rows"].append(
                    int(transition_balanced_grid_rows[episode_id])
                )
            info = next_info
            if terminated or truncated:
                break
        env.close()

    dtype_map = {
        "observations": np.float32, "commanded_actions": np.float32,
        "actions": np.float32, "residual_actions": np.float32,
        "rewards": np.float64, "next_observations": np.float32,
        "terminated": np.bool_, "truncated": np.bool_, "dones": np.bool_,
        "episode_ids": np.int32, "step_indices": np.int16,
        "time_seconds": np.float32, "scenario_ids": np.int32,
        "group_ids": np.int16, "seeds": np.int64, "abilities": np.float32,
        "behavior_profile_codes": np.int8, "participation_low": np.bool_,
        "recruitment_fractions": np.float32, "gaze_grade_codes": np.int8,
        "gaze_relative_errors": np.float32, "patient_active_force_n": np.float32,
        "patient_passive_force_n": np.float32, "robot_force_n": np.float32,
        "tracking_errors_m": np.float32, "capacity_limited": np.bool_,
        "challenge_recovery_occurred": np.bool_, "robot_force_limited": np.bool_,
        "numerical_failure": np.bool_, "action_boundary": np.bool_,
        "joint_state_codes": np.int8, "block_outer_step_count": np.int16,
        "block_discount_to_next_state": np.float64,
        "block_target_reached": np.bool_, "action_run_ids": np.int16,
        "action_lock_reason_codes": np.int8, "action_changed": np.bool_,
        "action_proposals": np.float32, "action_proposal_deferred": np.bool_,
        "gaze_event_started": np.bool_, "gaze_event_recovered": np.bool_,
        "participation_changed": np.bool_,
        "collection_stratum_codes": np.int8,
    }
    if matched_cyclic:
        dtype_map.update({
            "base_scenario_ids": np.int32,
            "action_schedule_rotations": np.int8,
        })
    elif matched_transition_balanced:
        dtype_map.update({
            "base_scenario_ids": np.int32,
            "action_schedule_rows": np.int8,
        })
    if include_reward_components:
        dtype_map.update({
            "r_tracking": np.float64,
            "r_robot_contribution": np.float64,
            "r_action_smoothness": np.float64,
        })
    arrays = {
        name: np.asarray(values, dtype=dtype_map[name])
        for name, values in records.items()
    }
    arrays["sampling_weights"] = _sampling_weights(arrays["joint_state_codes"])
    episode_dtypes = {
        "episode_ids": np.int32, "scenario_ids": np.int32,
        "group_ids": np.int16, "seeds": np.int64, "abilities": np.float32,
        "behavior_profile_codes": np.int8,
        "low_recruitment_fractions": np.float32,
        "initial_phases_rad": np.float32,
        "trajectory_periods_seconds": np.float32,
        "gaze_source_sequence_indices": np.int16,
        "gaze_source_start_indices": np.int32,
        "collection_stratum_codes": np.int8,
    }
    if matched_cyclic:
        episode_dtypes.update({
            "base_scenario_ids": np.int32,
            "action_schedule_rotations": np.int8,
        })
    elif matched_transition_balanced:
        episode_dtypes.update({
            "base_scenario_ids": np.int32,
            "action_schedule_rows": np.int8,
        })
    for name, values in episode_records.items():
        arrays[f"episode_{name}"] = np.asarray(values, dtype=episode_dtypes[name])

    provenance = [
        Path(__file__),
        Path(__file__).parents[1] / "v10_env" / "env.py",
        Path(__file__).parents[1] / "v10_env" / "behavior.py",
        Path(__file__).parents[1] / "v10_env" / "patient.py",
        Path(__file__).parents[2]
        / "scripts"
        / "build_constrained_complete_session_replay_v10.py",
    ]
    if config_path is not None:
        provenance.append(Path(config_path))
    provenance.extend(Path(path) for path in additional_provenance_paths)
    manifest: dict[str, object] = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "split": split_name,
        "temporal_contract": CONSTRAINED_REPLAY_PROFILE,
        "episode_seconds": config.episode_seconds,
        "decision_interval_seconds": DECISION_INTERVAL_SECONDS,
        "physical_outer_steps_per_transition": repeat_steps,
        "micro_discount_gamma": config.reward_discount_gamma,
        "macro_discount_gamma": config.reward_discount_gamma ** repeat_steps,
        "minimum_action_hold_seconds": 2.0,
        "minimum_action_hold_blocks": hold_blocks,
        "gaze_abnormal_lock": "hold current action until gaze returns to normal",
        "gaze_recovery_hold_seconds": 2.0,
        "participation_response_hold_seconds": 2.0,
        "action_schedule_mode": (
            "fixed_zero_residual"
            if fixed_reference
            else (
                "matched_cyclic_calibration_grid"
                if matched_cyclic
                else (
                    "matched_transition_balanced_calibration_grid"
                    if matched_transition_balanced
                    else "constrained_exploration"
                )
            )
        ),
        "matched_cyclic_rotations": (
            len(env.action_contract.calibration_residual_grid)
            if matched_cyclic
            else None
        ),
        "matched_transition_balanced_rows": (
            len(env.action_contract.calibration_residual_grid)
            if matched_transition_balanced
            else None
        ),
        "collection_stratum_names": [
            "constrained_exploration", "fixed_zero_reference"
        ],
        "lock_reason_names": list(LOCK_REASON_NAMES),
        "behavior_profile_names": list(BEHAVIOR_PROFILE_NAMES),
        "gaze_grade_names": list(GAZE_GRADES),
        "joint_state_names": list(JOINT_STATE_NAMES),
        "allowed_gaze_trials": (
            sorted(allowed_gaze_trials) if allowed_gaze_trials is not None else None
        ),
        "gaze_mechanism_changed": False,
        "patient_mechanism_changed": False,
        "reward_changed": False,
        "observation_changed": False,
        "action_contract_changed": False,
        "reward_components_recorded": bool(include_reward_components),
        "source_hashes": {str(path): _sha256(path) for path in provenance},
    }
    return ReplayTestbench(arrays=arrays, manifest=manifest)
