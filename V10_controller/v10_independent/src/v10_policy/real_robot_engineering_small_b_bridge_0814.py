"""Isolated 10 Hz real-robot bridge for the engineering-only small B."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import torch

from v10_candidates.continuous_task_first import TaskMode
from v10_candidates.continuous_task_first_sac import (
    ContinuousOrderedHistory,
)
from v10_candidates.device_continuous_task_first_sac import (
    DeviceContinuousTaskFirstSAC,
)
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_policy.real_robot_outer_bridge_0811 import (
    EXPECTED_ACTION_PROFILE,
    EXPECTED_B_OBSERVATION_PROFILE,
    RealRobotObservableSample,
    RealRobotOuterBridge0811,
    RealRobotOuterDecision,
    _parameters3,
)


ENGINEERING_SMALL_B_CHECKPOINT_SHA256 = (
    "3c057bac35976d596246a6da09e321e92a317530663f4ce2184191582735c1a0"
)
DECISION_INTERVAL_SECONDS = 0.1
HISTORY_STEPS = 40
EVIDENCE_DECISIONS = 5
INFERENCE_DEVICE = "cuda"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _AssistanceReductionHold:
    """Exact B-side 0.5 s reduction hold used by the 10 Hz simulator."""

    def __init__(self, decisions: int) -> None:
        self.decisions = int(decisions)
        self.target_residual: float | None = None
        self.remaining = 0

    def apply(
        self,
        *,
        mode: TaskMode,
        proposed_residual: float,
        current_applied_residual: float,
    ) -> tuple[float, str]:
        proposed = float(proposed_residual)
        current = float(current_applied_residual)
        if not np.isfinite((proposed, current)).all():
            raise ValueError("reduction-hold residuals must be finite")
        if mode is not TaskMode.THERAPY:
            self.target_residual = None
            self.remaining = 0
            return proposed, "inactive"
        if self.target_residual is not None:
            if proposed > self.target_residual + 1e-12:
                self.target_residual = None
                self.remaining = 0
                return proposed, "interrupted_by_assistance_increase"
            held = self.target_residual
            self.remaining -= 1
            if self.remaining <= 0:
                self.target_residual = None
                self.remaining = 0
            return held, "holding_reduction"
        if proposed < current - 1e-12:
            self.target_residual = proposed
            self.remaining = self.decisions - 1
            if self.remaining == 0:
                self.target_residual = None
            return proposed, "started_reduction"
        return proposed, "inactive"


class RealRobotEngineeringSmallBBridge0814(RealRobotOuterBridge0811):
    """Load only the pinned engineering B with its actual 10 Hz timing."""

    def __init__(
        self,
        *,
        condition: str,
        task_center_xy_m: Sequence[float],
        task_radius_m: float = 0.08,
        decision_interval_seconds: float = DECISION_INTERVAL_SECONDS,
        a_checkpoint: str | Path | None = None,
        b_checkpoint: str | Path | None = None,
    ) -> None:
        if condition != "B":
            raise ValueError("the engineering 0814 bridge permits condition B only")
        del a_checkpoint  # The shared 0811 entry always supplies both path arguments.
        if not np.isclose(decision_interval_seconds, DECISION_INTERVAL_SECONDS):
            raise ValueError("the engineering small B requires a 0.1 s decision interval")
        super().__init__(
            condition="B",
            task_center_xy_m=task_center_xy_m,
            task_radius_m=task_radius_m,
            decision_interval_seconds=DECISION_INTERVAL_SECONDS,
            b_checkpoint=b_checkpoint,
        )
        self._warmup_frozen_policy()

    def _load_frozen_policy(
        self, checkpoint_path: Path, condition: str
    ) -> tuple[DeviceContinuousTaskFirstSAC, str]:
        if condition != "B":
            raise ValueError("engineering bridge can load B only")
        path = checkpoint_path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha256(path)
        if digest != ENGINEERING_SMALL_B_CHECKPOINT_SHA256:
            raise ValueError("engineering small-B checkpoint hash mismatch")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        expected = {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "condition": "B",
            "status": "engineering_small_B_10hz",
            "engineering_only": True,
            "paper_evidence": False,
            "decision_interval_seconds": DECISION_INTERVAL_SECONDS,
            "history_steps": HISTORY_STEPS,
            "evidence_decisions": EVIDENCE_DECISIONS,
            "observation_dim": 12,
            "observation_profile": EXPECTED_B_OBSERVATION_PROFILE,
            "action_profile": EXPECTED_ACTION_PROFILE,
        }
        mismatch = {
            key: (checkpoint.get(key), value)
            for key, value in expected.items()
            if checkpoint.get(key) != value
        }
        timing = checkpoint.get("timing", {})
        if timing.get("name") != "outer10hz_history4s_outcome0p5s":
            mismatch["timing.name"] = (
                timing.get("name"),
                "outer10hz_history4s_outcome0p5s",
            )
        if mismatch:
            raise ValueError(f"engineering small-B metadata mismatch: {mismatch}")
        state = checkpoint["learner"]
        learner = DeviceContinuousTaskFirstSAC(
            12,
            action_contract=self.action_contract,
            seed=int(checkpoint["seeds"]["training"]),
            gamma=float(state["gamma"]),
            tau=float(state["tau"]),
            initial_alpha=float(torch.exp(state["log_alpha"]).item()),
            target_entropy=float(state["target_entropy"]),
            hidden_dim=48,
            device=INFERENCE_DEVICE,
        )
        for name in ("actor", "tracking_critics", "therapeutic_critics"):
            getattr(learner, name).load_state_dict(state[name])
            getattr(learner, name).eval()
        with torch.no_grad():
            learner.log_alpha.copy_(state["log_alpha"])
        learner.update_count = int(state["update_count"])
        return learner, digest

    def _warmup_frozen_policy(self) -> None:
        """Materialize the batch-1 and 65-action CUDA paths before trial time."""

        assert self.learner is not None
        self.inference_warmup_completed = False
        observations = np.zeros((HISTORY_STEPS, 12), dtype=np.float32)
        previous_actions = np.zeros((HISTORY_STEPS, 1), dtype=np.float32)
        valid = np.ones(HISTORY_STEPS, dtype=np.float32)
        update_count = self.learner.update_count
        started = time.perf_counter()
        self.learner.decide(
            observations,
            previous_actions,
            valid,
            mode=TaskMode.RECOVERY,
            current_applied_residual=0.0,
            deterministic=True,
        )
        torch.cuda.synchronize(self.learner.device)
        if self.learner.update_count != update_count:
            raise RuntimeError("frozen-policy warmup changed the learner update count")
        self.inference_warmup_latency_s = float(time.perf_counter() - started)
        self.inference_warmup_completed = True

    def reset(self) -> None:
        super().reset()
        self.history = ContinuousOrderedHistory(12, HISTORY_STEPS)
        self._reduction_hold = _AssistanceReductionHold(EVIDENCE_DECISIONS)

    @staticmethod
    def _held_branch(base: str, status: str) -> str:
        if status == "startup_neutral_evidence_hold":
            return status
        if status == "holding_reduction":
            return "therapy_reduction_hold"
        if status == "started_reduction":
            return f"{base}_reduction_started"
        if status == "interrupted_by_assistance_increase":
            return f"{base}_increase_interrupt"
        return base

    def _learned_decision(
        self,
        sample: RealRobotObservableSample,
        raw_observation: dict[str, float],
        observation: np.ndarray,
        block_median: float | None,
    ) -> RealRobotOuterDecision:
        assert self.learner is not None
        if not self.inference_warmup_completed:
            raise RuntimeError("CUDA inference warmup must finish before runtime decisions")
        current_residual = self.impedance_map.stiffness_to_residual(
            sample.current_k_n_per_m
        )
        self.history.append(observation, self._last_requested_normalized)
        history_observations, history_previous_actions, history_valid = (
            self.history.snapshot()
        )
        inference_started = time.perf_counter()
        policy = self.learner.decide(
            history_observations,
            history_previous_actions,
            history_valid,
            mode=self.supervisor.mode,
            current_applied_residual=current_residual,
            deterministic=True,
        )
        inference_completed = time.perf_counter()
        held_target, hold_status = self._reduction_hold.apply(
            mode=self.supervisor.mode,
            proposed_residual=policy.selected_residual_target,
            current_applied_residual=current_residual,
        )
        if self._decision_index < EVIDENCE_DECISIONS:
            held_target = 0.0
            hold_status = "startup_neutral_evidence_hold"
        processed = self.action_contract.process(
            [held_target],
            previous_action=[current_residual],
            dt_seconds=DECISION_INTERVAL_SECONDS,
        )
        requested_residual = float(processed.applied[0])
        requested_normalized = float(
            self.action_contract.residual_to_normalized([requested_residual])[0]
        )
        self._last_requested_normalized = requested_normalized
        parameters = self.impedance_map.residual_to_parameters(requested_residual)
        return RealRobotOuterDecision(
            condition="B",
            decision_index=self._decision_index,
            mode=self.supervisor.mode.value,
            selection_branch=self._held_branch(policy.selection_branch, hold_status),
            requested_delta_k=requested_residual,
            requested_normalized_action=requested_normalized,
            block_median_tracking_error_m=block_median,
            parameters=_parameters3(parameters),
            checkpoint_sha256=self.checkpoint_sha256,
            observation_profile=self.observation_contract.profile.value,
            observation_order=tuple(self.observation_contract.order),
            raw_observation={name: float(value) for name, value in raw_observation.items()},
            normalized_observation=tuple(float(value) for value in observation),
            history_observations=tuple(
                tuple(float(value) for value in row) for row in history_observations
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
            inference_latency_s=float(inference_completed - inference_started),
            policy_selected_normalized_target=float(
                policy.selected_normalized_target
            ),
            policy_selected_residual_target=float(policy.selected_residual_target),
            reduction_hold_status=hold_status,
        )

    def step(self, sample: RealRobotObservableSample) -> RealRobotOuterDecision | None:
        self._update_kinematics(sample)
        timestamp = float(sample.timestamp_s)
        if (
            self._next_decision_time is not None
            and timestamp + 1e-9 < self._next_decision_time
        ):
            return None

        evidence_boundary = self._decision_index > 0 and (
            self._decision_index % EVIDENCE_DECISIONS == 0
        )
        block_median = (
            float(np.median(np.asarray(self._block_errors, dtype=np.float64)))
            if evidence_boundary
            else None
        )
        if block_median is not None:
            self.supervisor.observe_completed_block(block_median)

        raw, normalized = self._observation(sample)
        decision = self._learned_decision(sample, raw, normalized, block_median)
        self._decision_index += 1
        self._next_decision_time = timestamp + DECISION_INTERVAL_SECONDS
        if self._decision_index == 1 or evidence_boundary:
            self._block_errors.clear()
        return decision
