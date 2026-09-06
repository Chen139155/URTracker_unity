"""Audit the isolated per-decision tracking-cost replay interface."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    CostBearingEpisodeSequenceReplay,
    TrackingCostActionRepeatWrapper,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.macro_action import DiscountedActionRepeatWrapper  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONTRACT = ROOT / "docs" / "V10_COST_BEARING_RECURRENT_REPLAY_INTERFACE_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_COST_BEARING_RECURRENT_REPLAY_INTERFACE_AUDIT.json"
SMOKE = ROOT / "reports" / "E1_COST_BEARING_RECURRENT_REPLAY_INTERFACE_SMOKE.npz"
CONFIG = ROOT / "configs" / "v10_default.yaml"
SEED = 2026080721


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _env(config: V10EnvConfig, *, cost: bool):
    scenario = pilot._training_scenarios()[0]
    base = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=SEED,
        scenarios=(scenario,),
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    kwargs = {
        "repeat_steps": decision_repeat_steps(config),
        "micro_discount_gamma": config.reward_discount_gamma,
    }
    if cost:
        return TrackingCostActionRepeatWrapper(base, **kwargs)
    return DiscountedActionRepeatWrapper(base, **kwargs)


def _rollout(config: V10EnvConfig, *, cost: bool) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    env = _env(config, cost=cost)
    observations = []
    rewards = []
    components = []
    actions = []
    costs = []
    time_20 = []
    time_50 = []
    impulse = []
    force_limits = []
    terminated_values = []
    truncated_values = []
    try:
        observation, reset_info = env.reset(seed=SEED)
        observations.append(np.asarray(observation, dtype=np.float32))
        residuals = np.asarray(pilot.FIXED_RESIDUAL_GRID, dtype=np.float64)
        for decision in range(decisions_per_episode(config)):
            residual = residuals[decision % len(residuals)]
            action = env.action_contract.residual_to_normalized([residual]).astype(
                np.float32
            )
            observation, reward, terminated, truncated, info = env.step(action)
            actions.append(action.copy())
            rewards.append(float(reward))
            components.append(
                [
                    float(info["r_tracking"]),
                    float(info["r_robot_contribution"]),
                    float(info["r_action_smoothness"]),
                ]
            )
            observations.append(np.asarray(observation, dtype=np.float32))
            terminated_values.append(bool(terminated))
            truncated_values.append(bool(truncated))
            if cost:
                costs.append(float(info["macro_tracking_cost_m_s"]))
                time_20.append(float(info["macro_time_above_20mm_seconds"]))
                time_50.append(float(info["macro_time_above_50mm_seconds"]))
                impulse.append(float(info["macro_robot_force_impulse_n_s"]))
                force_limits.append(int(info["macro_robot_force_limit_count"]))
            if terminated or truncated:
                break
    finally:
        env.close()
    arrays = {
        "observations": np.stack(observations),
        "commanded_actions": np.stack(actions),
        "executed_actions": np.stack(actions),
        "rewards": np.asarray(rewards, dtype=np.float64),
        "reward_components": np.asarray(components, dtype=np.float64),
        "terminated": np.asarray(terminated_values, dtype=bool),
        "truncated": np.asarray(truncated_values, dtype=bool),
    }
    if cost:
        arrays.update(
            {
                "tracking_costs": np.asarray(costs, dtype=np.float64),
                "time_above_20mm_seconds": np.asarray(time_20, dtype=np.float64),
                "time_above_50mm_seconds": np.asarray(time_50, dtype=np.float64),
                "robot_force_impulse_n_s": np.asarray(impulse, dtype=np.float64),
                "robot_force_limit_counts": np.asarray(force_limits, dtype=np.int64),
            }
        )
    metadata = {
        name: reset_info[name]
        for name in (
            "training_scenario_id",
            "training_scenario_group_id",
            "training_schedule_epoch",
            "training_declared_scenario_seed",
            "training_episode_seed",
            "training_response_branch",
            "training_gaze_source_sequence_index",
            "training_gaze_source_start_index",
        )
    }
    return arrays, metadata


def run(config_path: Path = CONFIG) -> dict[str, Any]:
    for path in (REPORT, SMOKE):
        if path.exists():
            raise FileExistsError(f"cost-bearing interface artifact already exists: {path}")
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    original, original_metadata = _rollout(config, cost=False)
    candidate, candidate_metadata = _rollout(config, cost=True)
    replay = CostBearingEpisodeSequenceReplay(
        int(candidate["observations"].shape[1]),
        int(candidate["commanded_actions"].shape[1]),
        burn_in_steps=pilot.BURN_IN_STEPS,
        unroll_steps=pilot.UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=SEED,
    )
    replay.add_episode(
        session_id="cost-interface-smoke",
        scenario_group_id="paired-smoke",
        observations=candidate["observations"],
        commanded_actions=candidate["commanded_actions"],
        executed_actions=candidate["executed_actions"],
        rewards=candidate["rewards"],
        reward_components=candidate["reward_components"],
        terminated=candidate["terminated"],
        truncated=candidate["truncated"],
        tracking_costs=candidate["tracking_costs"],
    )
    batch = replay.sample(32)
    aligned = all(
        np.array_equal(
            batch.tracking_costs[row],
            candidate["tracking_costs"][indices],
        )
        for row, indices in enumerate(batch.decision_indices)
    )
    shared_fields = (
        "observations",
        "commanded_actions",
        "executed_actions",
        "rewards",
        "reward_components",
        "terminated",
        "truncated",
    )
    exact_fields = {
        name: bool(np.array_equal(original[name], candidate[name]))
        for name in shared_fields
    }
    gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
            and ACTION_CONTRACT_VERSION == "0.4-range-calibrated"
        ),
        "paired_provenance_exact": original_metadata == candidate_metadata,
        "original_behavior_bitwise_exact": all(exact_fields.values()),
        "complete_50_transition_episode": (
            len(candidate["tracking_costs"]) == 50
            and bool(candidate["truncated"][-1])
            and not bool(np.any(candidate["terminated"]))
        ),
        "cost_fields_finite_nonnegative": all(
            np.all(np.isfinite(candidate[name])) and np.all(candidate[name] >= 0.0)
            for name in (
                "tracking_costs",
                "time_above_20mm_seconds",
                "time_above_50mm_seconds",
                "robot_force_impulse_n_s",
            )
        ),
        "cost_replay_alignment_exact": aligned,
        "cost_batch_shape_exact": batch.tracking_costs.shape == (32, 12),
        "zero_robot_force_limits": int(
            np.sum(candidate["robot_force_limit_counts"])
        )
        == 0,
    }
    np.savez_compressed(SMOKE, **candidate)
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": time.perf_counter() - started,
        "scope": "isolated cost-bearing recurrent replay interface audit",
        "contract": str(CONTRACT.resolve()),
        "network_updates": 0,
        "actor_updates": 0,
        "critic_updates": 0,
        "sac_updates": 0,
        "original_metadata": original_metadata,
        "candidate_metadata": candidate_metadata,
        "exact_shared_fields": exact_fields,
        "episode_summary": {
            "decision_count": len(candidate["tracking_costs"]),
            "total_tracking_cost_m_s": float(np.sum(candidate["tracking_costs"])),
            "time_above_20mm_seconds": float(
                np.sum(candidate["time_above_20mm_seconds"])
            ),
            "time_above_50mm_seconds": float(
                np.sum(candidate["time_above_50mm_seconds"])
            ),
            "robot_force_impulse_n_s": float(
                np.sum(candidate["robot_force_impulse_n_s"])
            ),
        },
        "replay_batch": {
            "batch_size": len(batch.session_ids),
            "sequence_steps": int(batch.tracking_costs.shape[1]),
            "cost_alignment_exact": aligned,
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "smoke_artifact": str(SMOKE.resolve()),
        "smoke_sha256": _sha256(SMOKE),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                ROOT / "src" / "v10_candidates" / "cost_bearing_replay.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    result = run(CONFIG)
    print(
        json.dumps(
            {
                "all_gates_passed": result["all_gates_passed"],
                "failed_gates": [
                    name for name, value in result["gates"].items() if not value
                ],
                "episode_summary": result["episode_summary"],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if result["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
