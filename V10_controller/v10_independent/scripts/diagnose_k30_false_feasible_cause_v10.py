"""Diagnose false-feasible one-step tracking predictions without learning."""

from __future__ import annotations

import copy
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

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402


SOURCE_REPORT = ROOT / "reports" / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.json"
SOURCE_CHECKPOINT = (
    ROOT / "reports" / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.training_checkpoint.pt"
)
CONTRACT = ROOT / "docs" / "V10_K30_FALSE_FEASIBLE_CAUSE_DIAGNOSTIC_CONTRACT.md"
LEDGER = ROOT / "docs" / "V10_K30_FALSE_FEASIBLE_CAUSE_DIAGNOSTIC_DECISION_LEDGER.md"
REPORT = ROOT / "reports" / "E1_K30_FALSE_FEASIBLE_CAUSE_DIAGNOSTIC.json"

REPEATS = 32
DIAGNOSTIC_SEED = 2026080911
NEIGHBOUR_COUNTS = (5, 10, 20)
TOLERANCE_M = 0.020


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_learner(config: Any):
    checkpoint = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    expected = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "secondary_objective": "maximum_patient_active_task_support",
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f"checkpoint {key} mismatch")
    if not np.array_equal(
        np.asarray(checkpoint["residual_grid"], dtype=np.float64), base.RESIDUAL_GRID
    ):
        raise RuntimeError("checkpoint residual grid mismatch")
    learner = base.TaskFirstDiscreteSAC(
        observation_dim=13,
        action_count=len(base.RESIDUAL_GRID),
        seed=base.TRAIN_SEED,
        gamma=config.reward_discount_gamma_per_decision,
        secondary_objective="maximum_patient_active_task_support",
    )
    state = checkpoint["learner"]
    learner.actor.load_state_dict(state["actor"])
    learner.tracking_critics.load_state_dict(state["tracking_critics"])
    learner.force_critics.load_state_dict(state["force_critics"])
    learner.target_tracking_critics.load_state_dict(state["target_tracking_critics"])
    learner.target_force_critics.load_state_dict(state["target_force_critics"])
    learner.log_alpha.data.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    for module in (
        learner.actor,
        learner.tracking_critics,
        learner.force_critics,
        learner.target_tracking_critics,
        learner.target_force_critics,
    ):
        module.eval()
    return learner, checkpoint


def _tracking_prediction(learner: Any, history: OrderedHistory, action_index: int) -> float:
    observations, previous_actions, valid = history.snapshot()
    tensors = (
        torch.as_tensor(observations, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(previous_actions, dtype=torch.long).unsqueeze(0),
        torch.as_tensor(valid, dtype=torch.float32).unsqueeze(0),
    )
    with torch.no_grad():
        values = learner.tracking_critics(*tensors)
        transformed = learner._tracking_values(values)[0, action_index]
    return float(transformed.cpu())


def _history_features(history: OrderedHistory) -> np.ndarray:
    observations, previous_actions, valid = history.snapshot()
    residuals = np.zeros_like(previous_actions, dtype=np.float32)
    action_mask = valid.astype(bool) & (previous_actions < len(base.RESIDUAL_GRID))
    residuals[action_mask] = base.RESIDUAL_GRID[previous_actions[action_mask]]
    return np.concatenate(
        [observations.reshape(-1), residuals.astype(np.float32), valid.astype(np.float32)]
    ).astype(np.float64)


def _step_metrics(info: dict[str, Any]) -> dict[str, Any]:
    errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
    patient = np.asarray(
        info["macro_patient_active_task_supports_n"], dtype=np.float64
    )
    robot = np.asarray(info["macro_robot_task_supports_n"], dtype=np.float64)
    return {
        "physical_sample_count": int(errors.size),
        "block_fraction_above_20mm": float(np.mean(errors > TOLERANCE_M)),
        "block_median_error_mm": float(np.median(errors) * 1000.0),
        "block_mean_error_mm": float(np.mean(errors) * 1000.0),
        "block_maximum_error_mm": float(np.max(errors) * 1000.0),
        "block_final_error_mm": float(errors[-1] * 1000.0),
        "mean_patient_active_task_support_n": float(np.mean(patient)),
        "mean_robot_task_support_n": float(np.mean(robot)),
        "robot_force_limit_count": int(info["macro_robot_force_limit_count"]),
    }


def _replace_post_checkpoint_random_streams(branch: Any, seed: int) -> None:
    """Keep gaze/visual state; vary only environment and patient motor noise."""
    plant = branch.unwrapped
    environment_seed, patient_seed = np.random.SeedSequence(seed).spawn(2)
    plant.rng = np.random.default_rng(environment_seed)
    plant.patient.rng = np.random.default_rng(patient_seed)


def _make_training_histories(
    checkpoint: dict[str, Any], learner: Any
) -> list[dict[str, Any]]:
    histories: list[dict[str, Any]] = []
    for episode in checkpoint["training"]["episodes"]:
        trace = episode["decision_trace"]
        history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
        history.append(np.asarray(trace[0]["start_observation"], dtype=np.float32), None)
        for row in trace:
            action_index = int(row["requested_action_index"])
            histories.append(
                {
                    "feature": _history_features(history),
                    "action_index": action_index,
                    "label": float(row["block_fraction_above_20mm"]),
                    "prediction": _tracking_prediction(learner, history, action_index),
                }
            )
            history.append(
                np.asarray(row["next_observation"], dtype=np.float32), action_index
            )
    if len(histories) != 2000:
        raise RuntimeError(f"expected 2000 stored training histories, got {len(histories)}")
    return histories


def _neighbour_report(
    failed: dict[str, Any], training_histories: list[dict[str, Any]]
) -> dict[str, Any]:
    features = np.asarray([item["feature"] for item in training_histories])
    same_action = np.asarray(
        [item["action_index"] == failed["action_index"] for item in training_histories]
    )
    distances = np.sqrt(np.mean((features - failed["feature"]) ** 2, axis=1))
    candidates = np.flatnonzero(same_action)
    if not len(candidates):
        raise RuntimeError("no same-action training history exists")
    ordered = candidates[np.argsort(distances[candidates], kind="stable")]
    result: dict[str, Any] = {"same_action_count": int(len(candidates)), "by_k": {}}
    for count in NEIGHBOUR_COUNTS:
        selected = ordered[: min(count, len(ordered))]
        labels = np.asarray([training_histories[i]["label"] for i in selected])
        predictions = np.asarray(
            [training_histories[i]["prediction"] for i in selected]
        )
        result["by_k"][str(count)] = {
            "actual_block_violation_fraction": labels.astype(float).tolist(),
            "tracking_prediction": predictions.astype(float).tolist(),
            "distance_rms": distances[selected].astype(float).tolist(),
            "actual_mean": float(np.mean(labels)),
            "actual_std": float(np.std(labels)),
            "actual_fraction_above_0_5": float(np.mean(labels > 0.5)),
            "prediction_mean": float(np.mean(predictions)),
            "absolute_prediction_error_mean": float(np.mean(np.abs(predictions - labels))),
        }
    return result


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT}")
    torch.set_num_threads(1)
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    config = k30._temporary_k30_config()
    normalized_grid = base._normalized_grid(config)
    learner, checkpoint = _load_learner(config)
    training_histories = _make_training_histories(checkpoint, learner)
    failed_keys = {
        (int(ep["episode_index"]), int(row["decision_index"]))
        for ep in source["validation"]["learned"]["episodes"]
        for row in ep["decision_trace"]
        if row["policy_decision"]["selection_branch"] == "qualified_patient_support"
        and float(row["block_median_tracking_error_m"]) > TOLERANCE_M
    }
    if len(failed_keys) != 9:
        raise RuntimeError(f"expected 9 false-feasible checkpoints, got {len(failed_keys)}")

    env = base._env(
        config,
        scheduler_seed=base.VALIDATION_SCHEDULER_SEED,
        seed_namespace=base.VALIDATION_SCENARIO_NAMESPACE,
        gaze_trials=set(range(48, 48 + base.VALIDATION_EPISODES)),
    )
    checkpoints: list[dict[str, Any]] = []
    source_rows: dict[tuple[int, int], dict[str, Any]] = {}
    validation_reproduced = True
    unchanged_branch_reproduced = True
    try:
        for episode_index in range(base.VALIDATION_EPISODES):
            observation, reset_info = env.reset(
                seed=base.VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
            history.append(observation, None)
            expected_episode = source["validation"]["learned"]["episodes"][episode_index]
            for decision_index in range(base.decisions_per_episode(config)):
                row = expected_episode["decision_trace"][decision_index]
                state = history.snapshot()
                action_index = learner.act(*state, deterministic=True)
                validation_reproduced &= bool(
                    np.allclose(observation, np.asarray(row["start_observation"]), atol=1e-8, rtol=0.0)
                    and action_index == int(row["requested_action_index"])
                )
                branch_source = copy.deepcopy(env) if (episode_index, decision_index) in failed_keys else None
                observation, _, terminated, truncated, info = env.step(normalized_grid[action_index])
                actual_errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
                validation_reproduced &= bool(
                    np.allclose(actual_errors, np.asarray(row["tracking_error_trace_m"]), atol=1e-8, rtol=0.0)
                )
                key = (episode_index, decision_index)
                if key in failed_keys:
                    if branch_source is None:
                        raise RuntimeError("missing checkpoint clone")
                    exact_branch = copy.deepcopy(branch_source)
                    _, _, _, _, exact_info = exact_branch.step(normalized_grid[action_index])
                    unchanged_branch_reproduced &= bool(
                        np.allclose(
                            np.asarray(exact_info["macro_tracking_errors_m"]),
                            actual_errors,
                            atol=1e-8,
                            rtol=0.0,
                        )
                    )
                    exact_branch.close()
                    history_for_branch = copy.deepcopy(history)
                    failed = {
                        "episode_index": episode_index,
                        "decision_index": decision_index,
                        "action_index": action_index,
                        "delta_k": float(base.RESIDUAL_GRID[action_index]),
                        "feature": _history_features(history_for_branch),
                        "prediction": float(row["policy_decision"]["tracking_violation_values"][action_index]),
                        "source_block_fraction": float(row["block_fraction_above_20mm"]),
                    }
                    repetitions = []
                    for repeat_index in range(REPEATS):
                        branch = copy.deepcopy(branch_source)
                        seed = int(
                            np.random.SeedSequence(
                                DIAGNOSTIC_SEED,
                                spawn_key=(episode_index, decision_index, repeat_index),
                            ).generate_state(1, dtype=np.uint64)[0]
                        )
                        _replace_post_checkpoint_random_streams(branch, seed)
                        _, _, _, _, repeated_info = branch.step(normalized_grid[action_index])
                        repetitions.append(_step_metrics(repeated_info))
                        branch.close()
                    failed["repetitions"] = repetitions
                    failed["replay_neighbours"] = _neighbour_report(failed, training_histories)
                    checkpoints.append(failed)
                    branch_source.close()
                history.append(observation, action_index)
                if terminated or truncated:
                    break
    finally:
        env.close()
    if not validation_reproduced:
        raise RuntimeError("frozen validation trace did not reproduce exactly")
    if not unchanged_branch_reproduced:
        raise RuntimeError("unchanged-RNG branch did not reproduce exactly")
    if len(checkpoints) != 9:
        raise RuntimeError(f"expected 9 completed checkpoints, got {len(checkpoints)}")

    aggregate = []
    for item in checkpoints:
        fractions = np.asarray(
            [row["block_fraction_above_20mm"] for row in item["repetitions"]], dtype=np.float64
        )
        aggregate.append(
            {
                "episode_index": item["episode_index"],
                "decision_index": item["decision_index"],
                "action_index": item["action_index"],
                "delta_k": item["delta_k"],
                "frozen_tracking_prediction": item["prediction"],
                "source_block_fraction": item["source_block_fraction"],
                "qualification_frequency": float(np.mean(fractions <= 0.5)),
                "violation_frequency": float(np.mean(fractions > 0.5)),
                "fraction_quantiles": {
                    "q05": float(np.quantile(fractions, 0.05)),
                    "q50": float(np.quantile(fractions, 0.50)),
                    "q95": float(np.quantile(fractions, 0.95)),
                },
                "mixed_qualification_outcomes": bool(
                    np.any(fractions <= 0.5) and np.any(fractions > 0.5)
                ),
            }
        )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "K30 false-feasible cause diagnostic; no learning",
        "source_report": str(SOURCE_REPORT.resolve()),
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "reproduction": {
            "validation_sessions_reproduced": bool(validation_reproduced),
            "unchanged_rng_branches_reproduced": bool(unchanged_branch_reproduced),
            "false_feasible_checkpoint_count": len(checkpoints),
            "repeated_branch_count": len(checkpoints) * REPEATS,
        },
        "frozen_contract": {
            "patient_ability": 0.20,
            "response_branch": "challenge_responsive",
            "base_k_n_per_m": float(config.base_k_n_per_m),
            "base_d_n_s_per_m": float(config.base_d_n_s_per_m),
            "decision_interval_seconds": 0.5,
            "physical_samples_per_branch": 25,
            "repeats_per_checkpoint": REPEATS,
            "random_streams_varied": ["environment", "patient_motor"],
            "random_streams_held": ["gaze", "visual_response"],
            "learner_updates": 0,
        },
        "checkpoint_results": aggregate,
        "checkpoint_details": [
            {
                **{k: v for k, v in item.items() if k not in {"feature", "repetitions"}},
                "repetitions": item["repetitions"],
                "replay_neighbours": item["replay_neighbours"],
            }
            for item in checkpoints
        ],
        "aggregate": {
            "mixed_outcome_checkpoint_count": int(
                sum(item["mixed_qualification_outcomes"] for item in aggregate)
            ),
            "mean_qualification_frequency": float(
                np.mean([item["qualification_frequency"] for item in aggregate])
            ),
            "mean_violation_frequency": float(
                np.mean([item["violation_frequency"] for item in aggregate])
            ),
            "mean_frozen_prediction": float(
                np.mean([item["frozen_tracking_prediction"] for item in aggregate])
            ),
            "mean_empirical_violation_fraction": float(
                np.mean([item["fraction_quantiles"]["q50"] for item in aggregate])
            ),
        },
        "interpretation_boundary": (
            "Descriptive evidence only. Mixed repeated outcomes support an "
            "outcome-distribution hypothesis; consistently failed repeats with "
            "low predictions support systematic Critic error or coverage failure. "
            "No automatic mechanism choice is made."
        ),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (SOURCE_REPORT, SOURCE_CHECKPOINT, CONTRACT, LEDGER, Path(__file__))
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run()
    print(json.dumps({"report": str(REPORT), "aggregate": report["aggregate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
