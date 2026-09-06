"""Isolated 10 Hz real-robot bridge for the engineering-only small A."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import torch

from v10_candidates.continuous_task_first import TaskMode
from v10_candidates.continuous_task_first_sac import (
    ContinuousOrderedHistory,
    _critic_last_values,
)
from v10_candidates.delayed_feasible_gaze_task_first_sac import GRID_POINTS
from v10_candidates.processed_delayed_feasible_gaze_task_first_sac import (
    DeviceProcessedDelayedFeasibleGazeTaskFirstSAC,
)
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_policy.real_robot_engineering_small_b_bridge_0814 import (
    DECISION_INTERVAL_SECONDS,
    EVIDENCE_DECISIONS,
    HISTORY_STEPS,
    INFERENCE_DEVICE,
    RealRobotEngineeringSmallBBridge0814,
)
from v10_policy.real_robot_outer_bridge_0811 import (
    EXPECTED_A_OBSERVATION_PROFILE,
    EXPECTED_ACTION_PROFILE,
    RealRobotObservableSample,
    RealRobotOuterBridge0811,
    RealRobotOuterDecision,
    _parameters3,
)


ENGINEERING_SMALL_A_CHECKPOINT_SHA256 = (
    "465bb734bf7d6340c264b81673fede656099992ba88bcfc3dfdcbb3ac78029b6"
)
ENGINEERING_SMALL_B_CHECKPOINT_SHA256 = (
    "3c057bac35976d596246a6da09e321e92a317530663f4ce2184191582735c1a0"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _GazeAssistanceReductionHold:
    """Simulator-matched hold with A-only stronger-reduction restart."""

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
        allow_stronger_reduction_restart: bool,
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
            if (
                allow_stronger_reduction_restart
                and proposed < self.target_residual - 1e-12
            ):
                self.target_residual = proposed
                self.remaining = self.decisions - 1
                return proposed, "restarted_stronger_reduction"
            held = self.target_residual
            self.remaining -= 1
            if self.remaining <= 0:
                self.target_residual = None
                self.remaining = 0
            return held, "holding_reduction"
        if proposed < current - 1e-12:
            self.target_residual = proposed
            self.remaining = self.decisions - 1
            return proposed, "started_reduction"
        return proposed, "inactive"


class RealRobotEngineeringSmallABridge0814(
    RealRobotEngineeringSmallBBridge0814
):
    """Load only the pinned engineering A with its actual 10 Hz timing."""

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
        if condition != "A":
            raise ValueError("the engineering 0814 A bridge permits condition A only")
        del b_checkpoint
        if not np.isclose(decision_interval_seconds, DECISION_INTERVAL_SECONDS):
            raise ValueError("the engineering small A requires a 0.1 s decision interval")
        RealRobotOuterBridge0811.__init__(
            self,
            condition="A",
            task_center_xy_m=task_center_xy_m,
            task_radius_m=task_radius_m,
            decision_interval_seconds=DECISION_INTERVAL_SECONDS,
            a_checkpoint=a_checkpoint,
        )
        self._warmup_frozen_policy()

    def _load_frozen_policy(self, checkpoint_path: Path, condition: str):
        if condition != "A":
            raise ValueError("engineering A bridge can load A only")
        path = checkpoint_path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha256(path)
        if digest != ENGINEERING_SMALL_A_CHECKPOINT_SHA256:
            raise ValueError("engineering small-A checkpoint hash mismatch")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        expected = {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "condition": "A",
            "status": "engineering_small_A_10hz",
            "engineering_only": True,
            "paper_evidence": False,
            "decision_interval_seconds": DECISION_INTERVAL_SECONDS,
            "history_steps": HISTORY_STEPS,
            "evidence_decisions": EVIDENCE_DECISIONS,
            "observation_dim": 13,
            "observation_profile": EXPECTED_A_OBSERVATION_PROFILE,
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
        base_path = Path(checkpoint["base_B_checkpoint"])
        if (
            _sha256(base_path) != ENGINEERING_SMALL_B_CHECKPOINT_SHA256
            or checkpoint["base_B_checkpoint_sha256"]
            != ENGINEERING_SMALL_B_CHECKPOINT_SHA256
        ):
            mismatch["base_B_checkpoint_sha256"] = (
                checkpoint.get("base_B_checkpoint_sha256"),
                ENGINEERING_SMALL_B_CHECKPOINT_SHA256,
            )
        if mismatch:
            raise ValueError(f"engineering small-A metadata mismatch: {mismatch}")
        base = torch.load(base_path, map_location="cpu", weights_only=False)
        state = checkpoint["learner"]
        learner = DeviceProcessedDelayedFeasibleGazeTaskFirstSAC(
            base_training_state=base["learner"],
            action_contract=self.action_contract,
            seed=int(checkpoint["training_seed"]),
            gamma=float(state["gamma"]),
            hidden_dim=48,
            adapter_hidden_dim=32,
            delayed_hidden_dim=32,
            device=INFERENCE_DEVICE,
        )
        learner.load_inference_state(state)
        return learner, digest

    def _warmup_frozen_policy(self) -> None:
        """Warm both B-compatible base inference and A's 65-candidate path."""

        assert self.learner is not None
        self.inference_warmup_completed = False
        observations = np.zeros((HISTORY_STEPS, 13), dtype=np.float32)
        previous_actions = np.zeros((HISTORY_STEPS, 1), dtype=np.float32)
        valid = np.ones(HISTORY_STEPS, dtype=np.float32)
        update_count = self.learner.update_count
        delayed_update_count = self.learner.delayed_update_count
        started = time.perf_counter()

        # The normal-gaze call materializes A's exact B fallback path.
        self.learner.decide(
            observations,
            previous_actions,
            valid,
            mode=TaskMode.RECOVERY,
            current_applied_residual=0.0,
            deterministic=True,
        )

        # Materialize the gaze-specific 65-action critic path independently of
        # any policy outcome so startup data cannot decide whether it is warm.
        device = self.learner.device
        obs = torch.as_tensor(observations, device=device).unsqueeze(0)
        obs[..., 0] = 1.0
        previous = torch.as_tensor(previous_actions, device=device).unsqueeze(0)
        mask = torch.as_tensor(valid, device=device).unsqueeze(0)
        expanded = self.learner._expanded_histories(
            obs, previous, mask, GRID_POINTS
        )
        repeated_obs, repeated_previous, repeated_valid, actions = expanded
        with torch.no_grad():
            for critics in (
                self.learner.tracking_critics,
                self.learner.delayed_feasibility_critics,
                self.learner.therapeutic_critics,
            ):
                _critic_last_values(
                    critics,
                    repeated_obs,
                    repeated_previous,
                    repeated_valid,
                    actions,
                )
        torch.cuda.synchronize(device)
        if (
            self.learner.update_count != update_count
            or self.learner.delayed_update_count != delayed_update_count
        ):
            raise RuntimeError("frozen-policy warmup changed a learner update count")
        self.inference_warmup_latency_s = float(time.perf_counter() - started)
        self.inference_warmup_completed = True

    def reset(self) -> None:
        RealRobotOuterBridge0811.reset(self)
        self.history = ContinuousOrderedHistory(13, HISTORY_STEPS)
        self._reduction_hold = _GazeAssistanceReductionHold(EVIDENCE_DECISIONS)

    @staticmethod
    def _held_branch(base: str, status: str) -> str:
        if status == "restarted_stronger_reduction":
            return f"{base}_stronger_reduction_restart"
        return RealRobotEngineeringSmallBBridge0814._held_branch(base, status)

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
        started = time.perf_counter()
        policy = self.learner.decide(
            history_observations,
            history_previous_actions,
            history_valid,
            mode=self.supervisor.mode,
            current_applied_residual=current_residual,
            deterministic=True,
        )
        completed = time.perf_counter()
        gaze_reduction = bool(
            getattr(policy, "processed_gaze_present", False)
            and not getattr(policy, "B_fallback_used", True)
            and policy.selection_branch
            == "qualified_delayed_feasible_gaze_candidate"
        )
        held_target, hold_status = self._reduction_hold.apply(
            mode=self.supervisor.mode,
            proposed_residual=policy.selected_residual_target,
            current_applied_residual=current_residual,
            allow_stronger_reduction_restart=gaze_reduction,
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
            condition="A",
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
            history_observations=tuple(tuple(float(value) for value in row) for row in history_observations),
            history_previous_actions=tuple(float(value) for value in history_previous_actions[:, 0]),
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
            inference_started_monotonic_s=float(started),
            inference_completed_monotonic_s=float(completed),
            inference_latency_s=float(completed - started),
            policy_selected_normalized_target=float(
                policy.selected_normalized_target
            ),
            policy_selected_residual_target=float(policy.selected_residual_target),
            reduction_hold_status=hold_status,
            base_B_normalized_target=float(policy.base_B_normalized_target),
            base_B_residual_target=float(policy.base_B_residual_target),
            processed_gaze_present=bool(policy.processed_gaze_present),
            B_fallback_used=bool(policy.B_fallback_used),
            short_feasible_candidate_count=int(
                policy.short_feasible_candidate_count
            ),
            delayed_feasible_candidate_count=int(
                policy.delayed_feasible_candidate_count
            ),
            causally_beneficial_candidate_count=int(
                policy.causally_beneficial_candidate_count
            ),
            delayed_fallback_reason=str(policy.delayed_fallback_reason),
        )
