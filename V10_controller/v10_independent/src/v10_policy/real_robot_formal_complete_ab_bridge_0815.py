"""Formal real-robot dispatcher for the accepted complete 10 Hz A/B policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.device_continuous_task_first_sac import (
    DeviceContinuousTaskFirstSAC,
)
from v10_candidates.processed_delayed_feasible_gaze_task_first_sac import (
    DeviceProcessedDelayedFeasibleGazeTaskFirstSAC,
)
from v10_policy.real_robot_engineering_small_a_bridge_0814 import (
    RealRobotEngineeringSmallABridge0814,
)
from v10_policy.real_robot_engineering_small_b_bridge_0814 import (
    DECISION_INTERVAL_SECONDS,
    EVIDENCE_DECISIONS,
    HISTORY_STEPS,
    INFERENCE_DEVICE,
    RealRobotEngineeringSmallBBridge0814,
    _sha256,
)
from v10_policy.real_robot_outer_bridge_0811 import (
    EXPECTED_ACTION_PROFILE,
    EXPECTED_A_OBSERVATION_PROFILE,
    EXPECTED_B_OBSERVATION_PROFILE,
    RealRobotOuterBridge0811,
)


ROOT = Path(__file__).resolve().parents[2]
FORMAL_A_ROOT = ROOT / "reports" / "V10_10HZ_COMPLETE_A_ON_FINAL_B_20260815"
FORMAL_B_ROOT = ROOT / "reports" / "V10_10HZ_FINAL_B_ACTOR_ROUTE_20260814"
FORMAL_A_CHECKPOINT = FORMAL_A_ROOT / "final_A_10hz.checkpoint.pt"
FORMAL_B_CHECKPOINT = FORMAL_B_ROOT / "final_B_10hz.checkpoint.pt"
FORMAL_A_REPORT = FORMAL_A_ROOT / "report.json"
FORMAL_B_REPORT = FORMAL_B_ROOT / "report.json"
FORMAL_A_CHECKPOINT_SHA256 = (
    "6f358cb5909fbf5d6b5de566a725e3bc2050ef8b61e3786c27e6ae6e4da682c9"
)
FORMAL_B_CHECKPOINT_SHA256 = (
    "272665e4f7974cdffeb2305f5b2bca31f3123780fb443246afdeaba4c633c042"
)
TIMING_NAME = "outer10hz_history4s_outcome0p5s"


def _load_accepted_report(
    path: Path,
    *,
    condition: str,
    status: str,
    checkpoint: Path,
    checkpoint_sha256: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        report.get("project") != "V10"
        or report.get("condition") != condition
        or report.get("status") != status
        or report.get("all_passed") is not True
    ):
        raise ValueError(f"condition {condition} final report is not accepted")
    if condition == "A":
        reported_path = report.get("training", {}).get("checkpoint")
        reported_sha256 = report.get("training", {}).get("checkpoint_sha256")
    else:
        reported_path = report.get("checkpoint")
        reported_sha256 = report.get("checkpoint_sha256")
    if Path(str(reported_path)).resolve() != checkpoint.resolve():
        raise ValueError(f"condition {condition} final report checkpoint mismatch")
    if reported_sha256 != checkpoint_sha256:
        raise ValueError(f"condition {condition} final report hash mismatch")
    return report


def _compatibility_mismatch(
    checkpoint: dict[str, Any], *, condition: str, observation_profile: str
) -> dict[str, tuple[Any, Any]]:
    compatibility = checkpoint.get("compatibility", {})
    expected = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": observation_profile,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": EXPECTED_ACTION_PROFILE,
    }
    mismatch = {
        f"compatibility.{key}": (compatibility.get(key), value)
        for key, value in expected.items()
        if compatibility.get(key) != value
    }
    timing = compatibility.get("timing", {})
    timing_expected = {
        "name": TIMING_NAME,
        "decision_seconds": DECISION_INTERVAL_SECONDS,
        "history_steps": HISTORY_STEPS,
        "evidence_decisions": EVIDENCE_DECISIONS,
        "policy_hz": 10.0,
    }
    mismatch.update(
        {
            f"compatibility.timing.{key}": (timing.get(key), value)
            for key, value in timing_expected.items()
            if timing.get(key) != value
        }
    )
    if checkpoint.get("condition") != condition:
        mismatch["condition"] = (checkpoint.get("condition"), condition)
    return mismatch


class RealRobotFormalCompleteBBridge0815(RealRobotEngineeringSmallBBridge0814):
    """Deploy the accepted complete B with the proven 10 Hz runtime semantics."""

    def _load_frozen_policy(
        self, checkpoint_path: Path, condition: str
    ) -> tuple[DeviceContinuousTaskFirstSAC, str]:
        if condition != "B":
            raise ValueError("formal complete B bridge can load B only")
        path = checkpoint_path.resolve()
        if path != FORMAL_B_CHECKPOINT.resolve():
            raise ValueError("formal B must use the accepted complete checkpoint path")
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha256(path)
        if digest != FORMAL_B_CHECKPOINT_SHA256:
            raise ValueError("formal complete-B checkpoint hash mismatch")
        _load_accepted_report(
            FORMAL_B_REPORT,
            condition="B",
            status="complete_10hz_B_candidate",
            checkpoint=path,
            checkpoint_sha256=digest,
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        mismatch = _compatibility_mismatch(
            checkpoint,
            condition="B",
            observation_profile=EXPECTED_B_OBSERVATION_PROFILE,
        )
        if checkpoint.get("observation_dim") != 12:
            mismatch["observation_dim"] = (checkpoint.get("observation_dim"), 12)
        if mismatch:
            raise ValueError(f"formal complete-B metadata mismatch: {mismatch}")
        state = checkpoint["learner"]
        learner = DeviceContinuousTaskFirstSAC(
            12,
            action_contract=self.action_contract,
            seed=int(checkpoint["compatibility"]["seeds"]["training"]),
            gamma=float(state["gamma"]),
            tau=float(state["tau"]),
            initial_alpha=float(torch.exp(state["log_alpha"]).item()),
            target_entropy=float(state["target_entropy"]),
            hidden_dim=48,
            device=INFERENCE_DEVICE,
        )
        learner.load_inference_state(state)
        for name in ("actor", "tracking_critics", "therapeutic_critics"):
            getattr(learner, name).eval()
        return learner, digest


class RealRobotFormalCompleteABridge0815(RealRobotEngineeringSmallABridge0814):
    """Deploy the accepted complete A on its exact accepted frozen B."""

    def _load_frozen_policy(self, checkpoint_path: Path, condition: str):
        if condition != "A":
            raise ValueError("formal complete A bridge can load A only")
        path = checkpoint_path.resolve()
        if path != FORMAL_A_CHECKPOINT.resolve():
            raise ValueError("formal A must use the accepted complete checkpoint path")
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha256(path)
        if digest != FORMAL_A_CHECKPOINT_SHA256:
            raise ValueError("formal complete-A checkpoint hash mismatch")
        _load_accepted_report(
            FORMAL_A_REPORT,
            condition="A",
            status="complete_10hz_A_candidate",
            checkpoint=path,
            checkpoint_sha256=digest,
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        mismatch = _compatibility_mismatch(
            checkpoint,
            condition="A",
            observation_profile=EXPECTED_A_OBSERVATION_PROFILE,
        )
        expected_top = {
            "status": "complete_10hz_A_candidate_pending_evaluation",
            "engineering_only": False,
            "paper_evidence": True,
            "decision_interval_seconds": DECISION_INTERVAL_SECONDS,
            "history_steps": HISTORY_STEPS,
            "evidence_decisions": EVIDENCE_DECISIONS,
            "observation_dim": 13,
            "base_B_checkpoint_sha256": FORMAL_B_CHECKPOINT_SHA256,
        }
        mismatch.update(
            {
                key: (checkpoint.get(key), value)
                for key, value in expected_top.items()
                if checkpoint.get(key) != value
            }
        )
        base_path = Path(checkpoint["base_B_checkpoint"]).resolve()
        if base_path != FORMAL_B_CHECKPOINT.resolve():
            mismatch["base_B_checkpoint"] = (str(base_path), str(FORMAL_B_CHECKPOINT))
        elif _sha256(base_path) != FORMAL_B_CHECKPOINT_SHA256:
            mismatch["base_B_checkpoint_file_sha256"] = (
                _sha256(base_path),
                FORMAL_B_CHECKPOINT_SHA256,
            )
        if mismatch:
            raise ValueError(f"formal complete-A metadata mismatch: {mismatch}")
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


class RealRobotFormalCompleteABBridge0815:
    """Dispatch A/B to accepted complete policies and preserve legacy C/D."""

    def __new__(
        cls,
        *,
        condition: str,
        task_center_xy_m: Sequence[float],
        task_radius_m: float = 0.08,
        decision_interval_seconds: float = DECISION_INTERVAL_SECONDS,
        a_checkpoint: str | Path | None = None,
        b_checkpoint: str | Path | None = None,
    ):
        selected = str(condition).upper()
        if selected == "A":
            return RealRobotFormalCompleteABridge0815(
                condition="A",
                task_center_xy_m=task_center_xy_m,
                task_radius_m=task_radius_m,
                decision_interval_seconds=decision_interval_seconds,
                a_checkpoint=a_checkpoint,
            )
        if selected == "B":
            return RealRobotFormalCompleteBBridge0815(
                condition="B",
                task_center_xy_m=task_center_xy_m,
                task_radius_m=task_radius_m,
                decision_interval_seconds=decision_interval_seconds,
                b_checkpoint=b_checkpoint,
            )
        if selected in {"C", "D"}:
            return RealRobotOuterBridge0811(
                condition=selected,
                task_center_xy_m=task_center_xy_m,
                task_radius_m=task_radius_m,
                decision_interval_seconds=0.5,
                a_checkpoint=a_checkpoint,
                b_checkpoint=b_checkpoint,
            )
        raise ValueError("formal bridge permits only A, B, C, or D")
