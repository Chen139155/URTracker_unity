"""V10 A/B/C/D outer-loop bridge for the 0811 real-robot runtime.

The bridge does not control the robot directly. It converts observable runtime
samples into one parameter target every 0.5 seconds; ``main_test_0811.py`` may
log that target in shadow mode or send it through the existing ``cmd_q`` path.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Literal, Sequence

import numpy as np
import torch

from v10_bridge.action_contract import ActionContract, ImpedanceParameters
from v10_bridge.observation_contract import (
    ObservationContract,
    ObservationProfile,
    ObservationScales,
)
from v10_candidates.continuous_task_first import (
    MeasuredTaskModeSupervisor,
    TaskMode,
)
from v10_candidates.continuous_task_first_sac import (
    ContinuousOrderedHistory,
    ContinuousTaskFirstSAC,
)
from v10_policy.real_robot_comparison_conditions import (
    ErrorReductionRuleImpedance,
    FixedReferenceImpedance,
)


Condition = Literal["A", "B", "C", "D"]

EXPECTED_A_CHECKPOINT_SHA256 = (
    "8288367199c1070d787ca90dd5bccecf66f1c3dfbc5c4a3766ef6aae591f5376"
)
EXPECTED_B_CHECKPOINT_SHA256 = (
    "70ce7444f435aa8dcffb1ab60e2dd3e92c1c6f5bf20ebbd39432aed7597a1ca2"
)
EXPECTED_A_OBSERVATION_PROFILE = (
    "global_target_task_local_interaction_robot_force_gaze_applied_k"
)
EXPECTED_B_OBSERVATION_PROFILE = (
    "global_target_task_local_interaction_robot_force_applied_k"
)
EXPECTED_ACTION_PROFILE = "k_coupled_d_fixed_m_dk_m080_p120"
DECISION_INTERVAL_SECONDS = 0.5
TRACKING_TOLERANCE_M = 0.020


@dataclass(frozen=True)
class CalibratedRealRobotImpedanceMap:
    """Frozen Stage-3 residual-to-impedance calibration for conditions A/B."""

    lower_stiffness_n_per_m: float = 300.0
    neutral_stiffness_n_per_m: float = 450.0
    upper_stiffness_n_per_m: float = 800.0
    lower_residual: float = -0.8
    upper_residual: float = 1.2
    damping_reference_stiffness_n_per_m: float = 600.0
    damping_reference_n_s_per_m: float = 225.0
    inertia_kg: float = 100.0

    def residual_to_parameters(self, delta_k: float) -> ImpedanceParameters:
        residual = float(delta_k)
        if not np.isfinite(residual):
            raise ValueError("delta_k must be finite")
        if residual < self.lower_residual or residual > self.upper_residual:
            raise ValueError(
                f"delta_k must be within [{self.lower_residual}, {self.upper_residual}]"
            )
        if residual <= 0.0:
            stiffness = self.neutral_stiffness_n_per_m + (
                residual / abs(self.lower_residual)
            ) * (
                self.neutral_stiffness_n_per_m
                - self.lower_stiffness_n_per_m
            )
        else:
            stiffness = self.neutral_stiffness_n_per_m + (
                residual / self.upper_residual
            ) * (
                self.upper_stiffness_n_per_m
                - self.neutral_stiffness_n_per_m
            )
        damping = self.damping_reference_n_s_per_m * np.sqrt(
            stiffness / self.damping_reference_stiffness_n_per_m
        )
        return ImpedanceParameters(
            k=np.full(2, stiffness, dtype=np.float64),
            d=np.full(2, damping, dtype=np.float64),
            m=np.full(2, self.inertia_kg, dtype=np.float64),
        )

    def stiffness_to_residual(self, stiffness_n_per_m: float) -> float:
        stiffness = float(stiffness_n_per_m)
        if not np.isfinite(stiffness):
            raise ValueError("stiffness_n_per_m must be finite")
        stiffness = float(
            np.clip(
                stiffness,
                self.lower_stiffness_n_per_m,
                self.upper_stiffness_n_per_m,
            )
        )
        if stiffness <= self.neutral_stiffness_n_per_m:
            return self.lower_residual * (
                self.neutral_stiffness_n_per_m - stiffness
            ) / (
                self.neutral_stiffness_n_per_m
                - self.lower_stiffness_n_per_m
            )
        return self.upper_residual * (
            stiffness - self.neutral_stiffness_n_per_m
        ) / (
            self.upper_stiffness_n_per_m
            - self.neutral_stiffness_n_per_m
        )

    def manifest(self) -> dict[str, object]:
        residual_grid = (-0.8, -0.6, -0.4, -0.2, 0.0, 0.5, 1.0, 1.2)
        return {
            "mapping_id": "stage3_piecewise_k300_k450_k800_20260812",
            "lower_stiffness_n_per_m": self.lower_stiffness_n_per_m,
            "neutral_stiffness_n_per_m": self.neutral_stiffness_n_per_m,
            "upper_stiffness_n_per_m": self.upper_stiffness_n_per_m,
            "lower_residual": self.lower_residual,
            "upper_residual": self.upper_residual,
            "damping_law": "D=225*sqrt(K/600)",
            "inertia_kg": self.inertia_kg,
            "calibration_grid": [
                {
                    "delta_k": residual,
                    "K_n_per_m": float(
                        self.residual_to_parameters(residual).k[0]
                    ),
                    "D_n_s_per_m": float(
                        self.residual_to_parameters(residual).d[0]
                    ),
                }
                for residual in residual_grid
            ],
        }


def _vector2(value: Sequence[float], *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite two-dimensional vector")
    return result


def _positive_scalar(value: float, *, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parameters3(parameters: ImpedanceParameters) -> dict[str, np.ndarray]:
    def expand(value: np.ndarray) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (2,):
            raise ValueError("outer-loop impedance parameters must have two axes")
        return np.asarray([vector[0], vector[1], vector[1]], dtype=np.float64)

    return {
        "K": expand(parameters.k),
        "D": expand(parameters.d),
        "M": expand(parameters.m),
    }


@dataclass(frozen=True)
class RealRobotObservableSample:
    timestamp_s: float
    target_xy_m: np.ndarray
    endpoint_xy_m: np.ndarray
    gaze_relative_error: float
    interaction_force_xy_n: np.ndarray
    robot_command_force_xy_n: np.ndarray
    current_k_n_per_m: float

    def __post_init__(self) -> None:
        timestamp = float(self.timestamp_s)
        gaze = float(self.gaze_relative_error)
        current_k = float(self.current_k_n_per_m)
        if not np.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        if not np.isfinite(gaze) or gaze < 0.0:
            raise ValueError("gaze_relative_error must be finite and non-negative")
        if not np.isfinite(current_k) or current_k <= 0.0:
            raise ValueError("current_k_n_per_m must be finite and positive")
        object.__setattr__(
            self, "target_xy_m", _vector2(self.target_xy_m, name="target_xy_m")
        )
        object.__setattr__(
            self,
            "endpoint_xy_m",
            _vector2(self.endpoint_xy_m, name="endpoint_xy_m"),
        )
        object.__setattr__(
            self,
            "interaction_force_xy_n",
            _vector2(self.interaction_force_xy_n, name="interaction_force_xy_n"),
        )
        object.__setattr__(
            self,
            "robot_command_force_xy_n",
            _vector2(
                self.robot_command_force_xy_n,
                name="robot_command_force_xy_n",
            ),
        )


@dataclass(frozen=True)
class RealRobotOuterDecision:
    condition: str
    decision_index: int
    mode: str
    selection_branch: str
    requested_delta_k: float | None
    requested_normalized_action: float | None
    block_median_tracking_error_m: float | None
    parameters: dict[str, np.ndarray]
    checkpoint_sha256: str | None
    observation_profile: str | None = None
    observation_order: tuple[str, ...] | None = None
    raw_observation: dict[str, float] | None = None
    normalized_observation: tuple[float, ...] | None = None
    history_observations: tuple[tuple[float, ...], ...] | None = None
    history_previous_actions: tuple[float, ...] | None = None
    history_valid: tuple[float, ...] | None = None
    actor_normalized_target: float | None = None
    recovery_normalized_target: float | None = None
    actor_residual_target: float | None = None
    recovery_residual_target: float | None = None
    actor_tracking_first: float | None = None
    actor_tracking_second: float | None = None
    recovery_tracking_value: float | None = None
    actor_proposal_feasible: bool | None = None
    recovery_refined: bool | None = None
    inference_started_monotonic_s: float | None = None
    inference_completed_monotonic_s: float | None = None
    inference_latency_s: float | None = None
    policy_selected_normalized_target: float | None = None
    policy_selected_residual_target: float | None = None
    reduction_hold_status: str | None = None
    base_B_normalized_target: float | None = None
    base_B_residual_target: float | None = None
    processed_gaze_present: bool | None = None
    B_fallback_used: bool | None = None
    short_feasible_candidate_count: int | None = None
    delayed_feasible_candidate_count: int | None = None
    causally_beneficial_candidate_count: int | None = None
    delayed_fallback_reason: str | None = None


class RealRobotOuterBridge0811:
    """Run one frozen A/B/C/D outer condition at the learner decision rate."""

    def __init__(
        self,
        *,
        condition: Condition,
        task_center_xy_m: Sequence[float],
        task_radius_m: float = 0.08,
        decision_interval_seconds: float = DECISION_INTERVAL_SECONDS,
        a_checkpoint: str | Path | None = None,
        b_checkpoint: str | Path | None = None,
    ) -> None:
        if condition not in ("A", "B", "C", "D"):
            raise ValueError("condition must be one of A, B, C, or D")
        self.condition = condition
        self.task_center = _vector2(task_center_xy_m, name="task_center_xy_m")
        self.task_radius_m = _positive_scalar(task_radius_m, name="task_radius_m")
        self.decision_interval_seconds = _positive_scalar(
            decision_interval_seconds,
            name="decision_interval_seconds",
        )
        self.action_contract = ActionContract(EXPECTED_ACTION_PROFILE)
        self.supervisor = MeasuredTaskModeSupervisor(TRACKING_TOLERANCE_M)
        self.observation_dimension = 12 if condition == "B" else 13
        observation_profile = (
            ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_APPLIED_K
            if condition == "B"
            else ObservationProfile.GLOBAL_TARGET_TASK_LOCAL_INTERACTION_ROBOT_FORCE_GAZE_APPLIED_K
        )
        self.history = ContinuousOrderedHistory(self.observation_dimension, 8)
        self.observation_contract = ObservationContract(
            observation_profile,
            scales=ObservationScales(
                target_center_x_m=float(self.task_center[0]),
                target_center_y_m=float(self.task_center[1]),
                target_radius_m=self.task_radius_m,
            ),
        )
        self.learner: ContinuousTaskFirstSAC | None = None
        self.checkpoint_sha256: str | None = None
        self.impedance_map = CalibratedRealRobotImpedanceMap()
        self.rule: ErrorReductionRuleImpedance | None = None
        self.fixed: FixedReferenceImpedance | None = None

        if condition in ("A", "B"):
            checkpoint = a_checkpoint if condition == "A" else b_checkpoint
            if checkpoint is None:
                raise ValueError(f"condition {condition} requires its frozen checkpoint")
            self.learner, self.checkpoint_sha256 = self._load_frozen_policy(
                Path(checkpoint), condition
            )
        elif condition == "C":
            self.rule = ErrorReductionRuleImpedance(
                low_stiffness_n_per_m=450.0,
                high_stiffness_n_per_m=800.0,
                error_threshold_m=TRACKING_TOLERANCE_M,
            )
        else:
            self.fixed = FixedReferenceImpedance()

        self.reset()

    def _load_frozen_policy(
        self,
        checkpoint_path: Path,
        condition: Literal["A", "B"],
    ) -> tuple[ContinuousTaskFirstSAC, str]:
        path = checkpoint_path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha256(path)
        expected_digest = (
            EXPECTED_A_CHECKPOINT_SHA256
            if condition == "A"
            else EXPECTED_B_CHECKPOINT_SHA256
        )
        expected_profile = (
            EXPECTED_A_OBSERVATION_PROFILE
            if condition == "A"
            else EXPECTED_B_OBSERVATION_PROFILE
        )
        expected_dimension = 13 if condition == "A" else 12
        if digest != expected_digest:
            raise ValueError(
                f"condition {condition} checkpoint hash does not match the frozen policy"
            )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        expected = {
            "project": "V10",
            "observation_profile": expected_profile,
            "action_profile": EXPECTED_ACTION_PROFILE,
            "history_steps": 8,
        }
        mismatch = {
            key: (checkpoint.get(key), value)
            for key, value in expected.items()
            if checkpoint.get(key) != value
        }
        if mismatch:
            raise ValueError(
                f"condition {condition} checkpoint metadata mismatch: {mismatch}"
            )
        state = checkpoint["learner"]
        learner = ContinuousTaskFirstSAC(
            expected_dimension,
            action_contract=self.action_contract,
            seed=int(checkpoint["seeds"]["training"]),
            gamma=float(state["gamma"]),
            tau=float(state["tau"]),
            initial_alpha=float(torch.exp(state["log_alpha"]).item()),
            target_entropy=float(state["target_entropy"]),
            hidden_dim=48,
        )
        for name in (
            "actor",
            "tracking_critics",
            "therapeutic_critics",
            "target_tracking_critics",
            "target_therapeutic_critics",
        ):
            getattr(learner, name).load_state_dict(state[name])
            getattr(learner, name).eval()
        with torch.no_grad():
            learner.log_alpha.copy_(state["log_alpha"])
        learner.update_count = int(state["update_count"])
        return learner, digest

    def reset(self) -> None:
        self.supervisor.reset()
        self.history = ContinuousOrderedHistory(self.observation_dimension, 8)
        self._decision_index = 0
        self._next_decision_time: float | None = None
        self._previous_timestamp: float | None = None
        self._previous_target: np.ndarray | None = None
        self._previous_error_m: float | None = None
        self._target_velocity = np.zeros(2, dtype=np.float64)
        self._error_rate_mps = 0.0
        self._block_errors: list[float] = []
        self._last_requested_normalized: float | None = None
        self._last_motion_unit: np.ndarray | None = None

    def _update_kinematics(self, sample: RealRobotObservableSample) -> None:
        error_m = float(np.linalg.norm(sample.target_xy_m - sample.endpoint_xy_m))
        timestamp = float(sample.timestamp_s)
        if self._previous_timestamp is not None:
            dt = timestamp - self._previous_timestamp
            if not np.isfinite(dt) or dt <= 0.0:
                raise ValueError("runtime sample timestamps must strictly increase")
            assert self._previous_target is not None
            self._target_velocity = (
                sample.target_xy_m - self._previous_target
            ) / dt
            assert self._previous_error_m is not None
            self._error_rate_mps = (error_m - self._previous_error_m) / dt
        self._previous_timestamp = timestamp
        self._previous_target = sample.target_xy_m.copy()
        self._previous_error_m = error_m
        self._block_errors.append(error_m)

    def _task_units(
        self,
        target: np.ndarray,
        endpoint: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        velocity_norm = float(np.linalg.norm(self._target_velocity))
        if velocity_norm > 1e-8:
            motion = self._target_velocity / velocity_norm
            self._last_motion_unit = motion.copy()
        elif self._last_motion_unit is not None:
            motion = self._last_motion_unit.copy()
        else:
            radial = target - self.task_center
            radial_norm = float(np.linalg.norm(radial))
            if radial_norm <= 1e-8:
                motion = np.asarray([1.0, 0.0], dtype=np.float64)
            else:
                radial /= radial_norm
                motion = np.asarray([-radial[1], radial[0]], dtype=np.float64)
            self._last_motion_unit = motion.copy()

        correction = target - endpoint
        correction_norm = float(np.linalg.norm(correction))
        if correction_norm > 1e-8:
            correction /= correction_norm
        else:
            correction = motion.copy()
        return motion, correction

    def _observation(
        self, sample: RealRobotObservableSample
    ) -> tuple[dict[str, float], np.ndarray]:
        motion, correction = self._task_units(
            sample.target_xy_m,
            sample.endpoint_xy_m,
        )
        error = sample.target_xy_m - sample.endpoint_xy_m
        if self.condition not in ("A", "B"):
            current_normalized = 0.0
        else:
            current_residual = self.impedance_map.stiffness_to_residual(
                sample.current_k_n_per_m
            )
            current_normalized = float(
                self.action_contract.residual_to_normalized([current_residual])[0]
            )
        raw = {
            "e_c_relative": float(sample.gaze_relative_error),
            "target_x_m": float(sample.target_xy_m[0]),
            "target_y_m": float(sample.target_xy_m[1]),
            "target_vx_mps": float(self._target_velocity[0]),
            "target_vy_mps": float(self._target_velocity[1]),
            "error_x_m": float(error[0]),
            "error_y_m": float(error[1]),
            "e_rate_mps": float(self._error_rate_mps),
            "f_motion_n": float(np.dot(sample.interaction_force_xy_n, motion)),
            "f_correction_n": float(
                np.dot(sample.interaction_force_xy_n, correction)
            ),
            "robot_force_motion_n": float(
                np.dot(sample.robot_command_force_xy_n, motion)
            ),
            "robot_force_correction_n": float(
                np.dot(sample.robot_command_force_xy_n, correction)
            ),
            "current_delta_k_norm": current_normalized,
        }
        if self.condition == "B":
            raw.pop("e_c_relative")
        return raw, self.observation_contract.normalize(raw)

    def _learned_decision(
        self,
        sample: RealRobotObservableSample,
        raw_observation: dict[str, float],
        observation: np.ndarray,
        block_median: float | None,
    ) -> RealRobotOuterDecision:
        assert self.learner is not None
        current_residual = self.impedance_map.stiffness_to_residual(
            sample.current_k_n_per_m
        )
        current_normalized = float(
            self.action_contract.residual_to_normalized([current_residual])[0]
        )
        self.history.append(observation, current_normalized)
        history_observations, history_previous_actions, history_valid = (
            self.history.snapshot()
        )
        inference_started = time.perf_counter()
        policy = self.learner.decide(
            *self.history.snapshot(),
            mode=self.supervisor.mode,
            current_applied_residual=current_residual,
            deterministic=True,
        )
        inference_completed = time.perf_counter()
        inference_latency_s = inference_completed - inference_started
        processed = self.action_contract.process(
            [policy.selected_residual_target],
            previous_action=[current_residual],
            dt_seconds=self.decision_interval_seconds,
        )
        requested_residual = float(processed.applied[0])
        requested_normalized = float(
            self.action_contract.residual_to_normalized([requested_residual])[0]
        )
        self._last_requested_normalized = requested_normalized
        parameters = self.impedance_map.residual_to_parameters(
            requested_residual
        )
        return RealRobotOuterDecision(
            condition=self.condition,
            decision_index=self._decision_index,
            mode=self.supervisor.mode.value,
            selection_branch=policy.selection_branch,
            requested_delta_k=requested_residual,
            requested_normalized_action=requested_normalized,
            block_median_tracking_error_m=block_median,
            parameters=_parameters3(parameters),
            checkpoint_sha256=self.checkpoint_sha256,
            observation_profile=self.observation_contract.profile.value,
            observation_order=tuple(self.observation_contract.order),
            raw_observation={
                name: float(value) for name, value in raw_observation.items()
            },
            normalized_observation=tuple(float(value) for value in observation),
            history_observations=tuple(
                tuple(float(value) for value in row)
                for row in history_observations
            ),
            history_previous_actions=tuple(
                float(value) for value in history_previous_actions[:, 0]
            ),
            history_valid=tuple(float(value) for value in history_valid),
            actor_normalized_target=float(policy.actor_normalized_target),
            recovery_normalized_target=float(policy.recovery_normalized_target),
            actor_residual_target=float(policy.actor_residual_target),
            recovery_residual_target=float(policy.recovery_residual_target),
            actor_tracking_first=float(policy.actor_tracking_first),
            actor_tracking_second=float(policy.actor_tracking_second),
            recovery_tracking_value=float(policy.recovery_tracking_value),
            actor_proposal_feasible=bool(policy.actor_proposal_feasible),
            recovery_refined=bool(policy.recovery_refined),
            inference_started_monotonic_s=float(inference_started),
            inference_completed_monotonic_s=float(inference_completed),
            inference_latency_s=float(inference_latency_s),
        )

    def step(
        self,
        sample: RealRobotObservableSample,
    ) -> RealRobotOuterDecision | None:
        self._update_kinematics(sample)
        timestamp = float(sample.timestamp_s)
        if self._next_decision_time is not None and timestamp < self._next_decision_time:
            return None

        block_median = (
            None
            if self._decision_index == 0
            else float(np.median(np.asarray(self._block_errors, dtype=np.float64)))
        )
        if block_median is not None:
            self.supervisor.observe_completed_block(block_median)

        if self.condition in ("A", "B"):
            raw_observation, normalized_observation = self._observation(sample)
            decision = self._learned_decision(
                sample,
                raw_observation,
                normalized_observation,
                block_median,
            )
        elif self.condition == "C":
            assert self.rule is not None
            rule = self.rule.command(
                desired_position_m=sample.target_xy_m,
                measured_position_m=sample.endpoint_xy_m,
            )
            decision = RealRobotOuterDecision(
                condition="C",
                decision_index=self._decision_index,
                mode=rule.state,
                selection_branch="twenty_mm_error_rule",
                requested_delta_k=None,
                requested_normalized_action=None,
                block_median_tracking_error_m=block_median,
                parameters=_parameters3(rule.parameters),
                checkpoint_sha256=None,
            )
        else:
            assert self.fixed is not None
            decision = RealRobotOuterDecision(
                condition="D",
                decision_index=self._decision_index,
                mode="fixed",
                selection_branch="fixed_reference",
                requested_delta_k=0.0,
                requested_normalized_action=0.0,
                block_median_tracking_error_m=block_median,
                parameters=_parameters3(self.fixed.command()),
                checkpoint_sha256=None,
            )

        self._decision_index += 1
        self._next_decision_time = timestamp + self.decision_interval_seconds
        self._block_errors.clear()
        return decision
