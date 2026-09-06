"""Flat per-step log schema for replaying V10 execution decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .safety_layer import SafetyDecision


@dataclass(frozen=True)
class StepLogRecord:
    run_id: str
    timestamp_seconds: float
    dt_seconds: float
    deadline_lateness_seconds: float
    missed_periods: int
    raw_observation: Mapping[str, float]
    normalized_observation: Sequence[float]
    raw_policy_action: Sequence[float] | None
    processed_policy_action: Sequence[float] | None
    policy_k: Sequence[float]
    policy_d: Sequence[float]
    policy_m: Sequence[float]
    applied_k: Sequence[float]
    applied_d: Sequence[float]
    applied_m: Sequence[float]
    force_motion_n: float
    force_correction_n: float
    force_magnitude_n: float
    position_force_n: Sequence[float]
    damping_force_n: Sequence[float]
    inertia_force_n: Sequence[float]
    pre_limit_command_force_n: Sequence[float]
    applied_command_force_n: Sequence[float]
    safety_state: str
    safety_trigger_reason: str
    policy_command_suppressed: bool
    model_hash: str
    config_hash: str
    observation_contract_version: str
    action_contract_version: str

    def to_flat_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record without hiding vector contents."""

        payload = asdict(self)
        for key, value in list(payload.items()):
            if isinstance(value, np.ndarray):
                payload[key] = value.tolist()
            elif isinstance(value, tuple):
                payload[key] = list(value)
        return payload


def decision_fields(decision: SafetyDecision) -> dict[str, Any]:
    """Extract the safety portion of a step record."""

    action = None if decision.action is None else decision.action.applied.tolist()
    return {
        "processed_policy_action": action,
        "policy_k": decision.policy_parameters.k.tolist(),
        "policy_d": decision.policy_parameters.d.tolist(),
        "policy_m": decision.policy_parameters.m.tolist(),
        "applied_k": decision.applied_parameters.k.tolist(),
        "applied_d": decision.applied_parameters.d.tolist(),
        "applied_m": decision.applied_parameters.m.tolist(),
        "force_magnitude_n": decision.force_magnitude_n,
        "safety_state": decision.state.value,
        "safety_trigger_reason": decision.trigger_reason,
        "policy_command_suppressed": decision.policy_command_suppressed,
    }

