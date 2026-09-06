"""Zero-update audit for the task-first constrained-SAC data interface."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    TrackingCostActionRepeatWrapper,
)
from v10_candidates.task_constrained_sac import (  # noqa: E402
    TaskConstrainedSACLearner,
)
from v10_candidates.task_standard_replay import (  # noqa: E402
    TaskStandardEpisodeSequenceReplay,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_env.macro_action import DiscountedActionRepeatWrapper  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONFIG = ROOT / "configs" / "v10_default.yaml"
REPORT = ROOT / "reports" / "E1_TASK_FIRST_MEDIAN_CONSTRAINED_INTERFACE_AUDIT.json"
SEED = 2026080821


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _make_env(config: V10EnvConfig, *, candidate: bool):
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
    if candidate:
        return TrackingCostActionRepeatWrapper(base, **kwargs)
    return DiscountedActionRepeatWrapper(base, **kwargs)


def _rollout(config: V10EnvConfig, *, candidate: bool) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    env = _make_env(config, candidate=candidate)
    observations: list[np.ndarray] = []
    rewards: list[float] = []
    components: list[list[float]] = []
    actions: list[np.ndarray] = []
    terminated_values: list[bool] = []
    truncated_values: list[bool] = []
    violation_counts: list[int] = []
    sample_counts: list[int] = []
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
            if candidate:
                violation_counts.append(
                    int(info["macro_tracking_violation_count"])
                )
                sample_counts.append(int(info["macro_executed_outer_steps"]))
            if terminated or truncated:
                break
    finally:
        env.close()
    arrays: dict[str, np.ndarray] = {
        "observations": np.stack(observations),
        "commanded_actions": np.stack(actions),
        "executed_actions": np.stack(actions),
        "rewards": np.asarray(rewards, dtype=np.float64),
        "reward_components": np.asarray(components, dtype=np.float64),
        "terminated": np.asarray(terminated_values, dtype=bool),
        "truncated": np.asarray(truncated_values, dtype=bool),
    }
    if candidate:
        arrays.update(
            {
                "tracking_violation_counts": np.asarray(
                    violation_counts, dtype=np.int64
                ),
                "tracking_sample_counts": np.asarray(sample_counts, dtype=np.int64),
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


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"audit artifact already exists: {REPORT}")
    config = V10EnvConfig.from_yaml(CONFIG)
    original, original_metadata = _rollout(config, candidate=False)
    candidate, candidate_metadata = _rollout(config, candidate=True)
    shared_fields = tuple(original)
    exact_shared_fields = {
        name: bool(np.array_equal(original[name], candidate[name]))
        for name in shared_fields
    }
    decision_count = decisions_per_episode(config)
    expected_physical_steps = decision_repeat_steps(config)
    replay = TaskStandardEpisodeSequenceReplay(
        int(candidate["observations"].shape[1]),
        int(candidate["commanded_actions"].shape[1]),
        burn_in_steps=pilot.BURN_IN_STEPS,
        unroll_steps=pilot.UNROLL_STEPS,
        expected_episode_steps=decision_count,
        expected_physical_steps_per_decision=expected_physical_steps,
        seed=SEED,
    )
    replay.add_episode(
        session_id="interface-smoke",
        scenario_group_id="paired-interface-smoke",
        observations=candidate["observations"],
        commanded_actions=candidate["commanded_actions"],
        executed_actions=candidate["executed_actions"],
        rewards=candidate["rewards"],
        reward_components=candidate["reward_components"],
        terminated=candidate["terminated"],
        truncated=candidate["truncated"],
        tracking_violation_counts=candidate["tracking_violation_counts"],
        tracking_sample_counts=candidate["tracking_sample_counts"],
    )
    batch = replay.sample(16)
    expected_fractions = (
        candidate["tracking_violation_counts"] / expected_physical_steps
    )
    cost_alignment = all(
        np.array_equal(
            batch.tracking_violation_fractions[row], expected_fractions[indices]
        )
        and np.array_equal(
            batch.tracking_sample_counts[row],
            candidate["tracking_sample_counts"][indices],
        )
        for row, indices in enumerate(batch.decision_indices)
    )
    target = TaskConstrainedSACLearner.tracking_value_target(
        torch.tensor([[[0.6]]]),
        torch.tensor([[[1.0]]]),
        torch.tensor([[[0.4]]]),
        torch.tensor([[[0.8]]]),
        0.9,
    )
    gates = {
        "paired_metadata_exact": original_metadata == candidate_metadata,
        "shared_environment_behavior_bitwise_exact": all(exact_shared_fields.values()),
        "complete_episode": (
            len(candidate["tracking_violation_counts"]) == decision_count
            and bool(candidate["truncated"][-1])
            and not bool(np.any(candidate["terminated"]))
        ),
        "every_block_has_expected_physical_samples": bool(
            np.all(candidate["tracking_sample_counts"] == expected_physical_steps)
        ),
        "violation_fraction_exact": bool(
            np.allclose(
                candidate["tracking_violation_counts"] / expected_physical_steps,
                expected_fractions,
                rtol=0.0,
                atol=1e-12,
            )
        ),
        "cost_replay_alignment_exact": bool(cost_alignment),
        "sampled_batch_shape_exact": batch.tracking_violation_fractions.shape
        == (16, pilot.BURN_IN_STEPS + pilot.UNROLL_STEPS),
        "tracking_target_formula_exact": bool(
            torch.allclose(target, torch.tensor([[[0.78]]]))
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "zero-update task-first constrained-SAC interface audit",
        "network_updates": 0,
        "environment_updates": int(len(candidate["rewards"])),
        "decision_count": decision_count,
        "physical_steps_per_decision": expected_physical_steps,
        "exact_shared_fields": exact_shared_fields,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "report": str(REPORT.resolve()),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                CONFIG,
                Path(__file__),
                ROOT / "src" / "v10_candidates" / "cost_bearing_replay.py",
                ROOT / "src" / "v10_candidates" / "task_standard_replay.py",
                ROOT / "src" / "v10_candidates" / "task_constrained_sac.py",
            )
        },
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name for name, value in report["gates"].items() if not value
                ],
                "report": report["report"],
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
