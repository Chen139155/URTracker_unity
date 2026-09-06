"""Continue the frozen K30 learner to collect histories from its current policy."""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
import diagnose_k30_false_feasible_cause_v10 as cause_diag  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402


SOURCE_CHECKPOINT = (
    ROOT / "reports" / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.training_checkpoint.pt"
)
SOURCE_REPORT = ROOT / "reports" / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.json"
CONTRACT = ROOT / "docs" / "V10_K30_CURRENT_POLICY_COVERAGE_CONTINUATION_CONTRACT.md"
LEDGER = ROOT / "docs" / "V10_K30_CURRENT_POLICY_COVERAGE_CONTINUATION_DECISION_LEDGER.md"
REPORT = ROOT / "reports" / "E1_K30_CURRENT_POLICY_COVERAGE_CONTINUATION.json"
CHECKPOINT = (
    ROOT / "reports" / "E1_K30_CURRENT_POLICY_COVERAGE_CONTINUATION.training_checkpoint.pt"
)

CONTINUATION_SEED = 2026080912
CONTINUATION_SCHEDULER_SEED = 2026080913
CONTINUATION_SCENARIO_NAMESPACE = 2026080914
CONTINUATION_GAZE_SOURCES = set(range(16, 32))
EPISODES = 16
UPDATES_PER_EPISODE = 50
REPLAY_CAPACITY = 8192
BATCH_SIZE = 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_learner(config: Any, checkpoint: dict[str, Any]):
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
    learner.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
    learner.tracking_optimizer.load_state_dict(checkpoint["tracking_optimizer"])
    learner.force_optimizer.load_state_dict(checkpoint["force_optimizer"])
    learner.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer"])
    schedule = checkpoint["training"]["target_entropy_schedule"]
    if not schedule:
        raise RuntimeError("source checkpoint lacks its entropy schedule")
    learner.target_entropy_fraction = float(schedule[-1]["target_entropy_fraction"])
    return learner


def _reconstruct_replay(checkpoint: dict[str, Any], config: Any):
    replay = base.TaskFirstHistoryTransitionReplay(
        13,
        len(base.RESIDUAL_GRID),
        base.HISTORY_STEPS,
        capacity=REPLAY_CAPACITY,
        seed=CONTINUATION_SEED,
    )
    for episode in checkpoint["training"]["episodes"]:
        trace = episode["decision_trace"]
        history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
        history.append(np.asarray(trace[0]["start_observation"], dtype=np.float32), None)
        for index, row in enumerate(trace):
            action_index = int(row["requested_action_index"])
            state = history.snapshot()
            next_history = copy.deepcopy(history)
            next_history.append(
                np.asarray(row["next_observation"], dtype=np.float32), action_index
            )
            replay.add(
                observations=state[0],
                previous_actions=state[1],
                valid=state[2],
                action=action_index,
                next_observations=next_history.observations,
                next_previous_actions=next_history.previous_actions,
                next_valid=next_history.valid,
                terminated=bool(index == len(trace) - 1),
                tracking_violation_fraction=float(row["block_fraction_above_20mm"]),
                tracking_signed_median_margin=float(
                    row["block_median_tracking_error_m"] / base.TOLERANCE_M - 1.0
                ),
                mean_robot_force_n=float(row["block_mean_robot_force_n"]),
                mean_patient_active_task_support_n=float(
                    row["block_mean_patient_active_task_support_n"]
                ),
            )
            history = next_history
    if len(replay) != 2000:
        raise RuntimeError(f"reconstructed replay has {len(replay)} transitions")
    return replay


def _train_continuation(config: Any, learner: Any, replay: Any):
    torch.manual_seed(CONTINUATION_SEED)
    rng = np.random.default_rng(CONTINUATION_SEED)
    normalized_grid = base._normalized_grid(config)
    env = base._env(
        config,
        scheduler_seed=CONTINUATION_SCHEDULER_SEED,
        seed_namespace=CONTINUATION_SCENARIO_NAMESPACE,
        gaze_trials=CONTINUATION_GAZE_SOURCES,
    )
    rows: list[dict[str, Any]] = []
    phase_counts: dict[float, int] = {}
    updates: list[Any] = []
    try:
        for episode_index in range(EPISODES):
            observation, reset_info = env.reset(
                seed=CONTINUATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            phase = float(reset_info["initial_phase_rad"])
            phase_key = min(
                (0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0),
                key=lambda value: abs(float(value) - phase),
            )
            if not np.isclose(phase, phase_key, atol=1e-12, rtol=0.0):
                raise RuntimeError("continuation phase outside approved four phases")
            phase_counts[float(phase_key)] = phase_counts.get(float(phase_key), 0) + 1
            history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
            history.append(observation, None)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            trace: list[dict[str, Any]] = []
            force_limit_count = 0
            terminated = False
            truncated = False
            for decision_index in range(base.decisions_per_episode(config)):
                state = history.snapshot()
                start_observation = np.asarray(observation, dtype=np.float64).copy()
                action_index = learner.act(*state, deterministic=False)
                observation, macro_reward, terminated, truncated, info = env.step(
                    normalized_grid[action_index]
                )
                next_history = copy.deepcopy(history)
                next_history.append(observation, action_index)
                block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
                block_forces = np.asarray(info["macro_robot_forces_n"], dtype=np.float64)
                trace.append(
                    base._decision_trace_row(
                        config=config,
                        decision_index=decision_index,
                        start_observation=start_observation,
                        next_observation=observation,
                        action_index=action_index,
                        macro_reward=macro_reward,
                        info=info,
                        block_errors=block_errors,
                        block_forces=block_forces,
                        selection_mode="continued_current_policy_stochastic_actor",
                    )
                )
                replay.add(
                    observations=state[0],
                    previous_actions=state[1],
                    valid=state[2],
                    action=action_index,
                    next_observations=next_history.observations,
                    next_previous_actions=next_history.previous_actions,
                    next_valid=next_history.valid,
                    terminated=bool(terminated or truncated),
                    tracking_violation_fraction=float(np.mean(block_errors > base.TOLERANCE_M)),
                    tracking_signed_median_margin=float(
                        np.median(block_errors) / base.TOLERANCE_M - 1.0
                    ),
                    mean_robot_force_n=float(np.mean(block_forces)),
                    mean_patient_active_task_support_n=float(
                        np.mean(np.asarray(info["macro_patient_active_task_supports_n"], dtype=np.float64))
                    ),
                )
                history = next_history
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                residuals.append(float(np.asarray(info["policy_action"])[0]))
                force_limit_count += int(info["macro_robot_force_limit_count"])
                if terminated or truncated:
                    break
            row = base._episode_summary(
                episode_index=episode_index,
                reset_info=reset_info,
                errors=errors,
                forces=forces,
                residuals=residuals,
                terminated=terminated,
                truncated=truncated,
                force_limit_count=force_limit_count,
                decision_trace=trace,
            )
            if not row["completed_by_time_limit"] or not row["finite"] or row["numerical_failure"]:
                raise RuntimeError("continuation episode failed physical integrity")
            rows.append(row)
            for _ in range(UPDATES_PER_EPISODE):
                result = learner.update(replay.sample(BATCH_SIZE))
                updates.append(result)
                if not result.all_finite:
                    raise RuntimeError("continuation update became non-finite")
    finally:
        env.close()
    return rows, phase_counts, updates, replay


def _validation_summary(report: dict[str, Any]) -> dict[str, Any]:
    episodes = report["validation"]["learned"]["episodes"]
    post_recovery = [
        episode["paper_aan_metrics"]["post_recovery"] for episode in episodes
    ]
    if any(row is None for row in post_recovery):
        raise RuntimeError("validation session did not recover")
    false_feasible = [
        row
        for episode in episodes
        for row in episode["decision_trace"]
        if row["policy_decision"]["selection_branch"] == "qualified_patient_support"
        and row["block_median_tracking_error_m"] > base.TOLERANCE_M
    ]
    return {
        "session_count": len(episodes),
        "all_complete_finite": all(
            episode["completed_by_time_limit"]
            and episode["finite"]
            and not episode["numerical_failure"]
            and episode["robot_force_limit_count"] == 0
            for episode in episodes
        ),
        "all_recovered": all(episode["recovered_within_session"] for episode in episodes),
        "false_feasible_count": len(false_feasible),
        "qualified_patient_support_decision_count": sum(
            row["policy_decision"]["selection_branch"] == "qualified_patient_support"
            for episode in episodes
            for row in episode["decision_trace"]
        ),
        "within_20mm_fraction": float(
            np.mean([row["fraction_within_20mm"] for row in post_recovery])
        ),
        "median_error_mm": float(
            np.median([row["median_tracking_error_m"] for row in post_recovery])
            * 1000.0
        ),
        "mean_patient_support_n": float(
            np.mean([row["mean_patient_active_task_support_n"] for row in post_recovery])
        ),
        "mean_robot_support_n": float(
            np.mean([row["mean_robot_task_support_n"] for row in post_recovery])
        ),
    }


def _critic_diagnostics(learner: Any, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    actual: list[float] = []
    predicted: list[float] = []
    actions: list[int] = []
    for episode in episodes:
        trace = episode["decision_trace"]
        history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
        history.append(np.asarray(trace[0]["start_observation"], dtype=np.float32), None)
        for row in trace:
            action_index = int(row["requested_action_index"])
            actual.append(float(row["block_fraction_above_20mm"]))
            predicted.append(cause_diag._tracking_prediction(learner, history, action_index))
            actions.append(action_index)
            history.append(
                np.asarray(row["next_observation"], dtype=np.float32), action_index
            )
    actual_array = np.asarray(actual, dtype=np.float64)
    predicted_array = np.asarray(predicted, dtype=np.float64)
    action_array = np.asarray(actions, dtype=np.int64)
    if not np.isfinite(actual_array).all() or not np.isfinite(predicted_array).all():
        raise RuntimeError("non-finite final Critic diagnostic")

    def metrics(mask: np.ndarray) -> dict[str, Any]:
        y = actual_array[mask]
        p = predicted_array[mask]
        correlation = (
            float(np.corrcoef(y, p)[0, 1])
            if len(y) > 1 and np.std(y) > 0.0 and np.std(p) > 0.0
            else None
        )
        return {
            "count": int(len(y)),
            "mean_absolute_error": float(np.mean(np.abs(p - y))),
            "root_mean_squared_error": float(np.sqrt(np.mean((p - y) ** 2))),
            "correlation": correlation,
        }

    return {
        "all_replay_transitions": metrics(np.ones(len(actual_array), dtype=bool)),
        "delta_k_p1_20": metrics(action_array == len(base.RESIDUAL_GRID) - 1),
    }


def run() -> dict[str, Any]:
    if REPORT.exists() or CHECKPOINT.exists():
        raise FileExistsError("continuation artifact already exists")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = k30._temporary_k30_config()
    source_checkpoint = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    learner = _load_learner(config, source_checkpoint)
    replay = _reconstruct_replay(source_checkpoint, config)
    rows, phase_counts, updates, replay = _train_continuation(config, learner, replay)
    validation = base._evaluate(
        config,
        base._normalized_grid(config),
        lambda history: learner.act(*history.snapshot(), deterministic=True),
        name="continued_current_policy_deterministic_validation",
        diagnostic_learner=learner,
    )
    validation_summary = _validation_summary({"validation": {"learned": validation}})
    all_replay_episodes = [*source_checkpoint["training"]["episodes"], *rows]
    critic_diagnostics = _critic_diagnostics(learner, all_replay_episodes)
    gates = {
        "exact_episode_count": len(rows) == EPISODES,
        "exact_decision_count": sum(row["decision_count"] for row in rows) == EPISODES * 50,
        "exact_update_count": len(updates) == EPISODES * UPDATES_PER_EPISODE,
        "balanced_phase_coverage": len(phase_counts) == 4 and all(count == 4 for count in phase_counts.values()),
        "all_updates_finite": all(result.all_finite for result in updates),
        "all_continuation_traces_complete": base._ordered_trace_complete(rows),
        "continuation_complete_finite_without_force_limit": all(
            row["completed_by_time_limit"]
            and row["finite"]
            and not row["numerical_failure"]
            and row["robot_force_limit_count"] == 0
            for row in rows
        ),
        "validation_complete_finite_without_force_limit": validation_summary["all_complete_finite"],
        "validation_ordered_traces_complete": base._ordered_trace_complete(
            validation["episodes"]
        ),
    }
    base.assert_patient_specific_primary_gates(gates)
    if not all(gates.values()):
        raise RuntimeError(f"continuation integrity gates failed: {gates}")
    state = learner.state_dict()
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "residual_grid": base.RESIDUAL_GRID,
            "history_steps": base.HISTORY_STEPS,
            "secondary_objective": "maximum_patient_active_task_support",
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "continuation": {
                "episode_count": EPISODES,
                "decision_count": EPISODES * 50,
                "joint_update_count": len(updates),
                "phase_counts": phase_counts,
                "replay_size": len(replay),
                "target_entropy_fraction": float(learner.target_entropy_fraction),
            },
            "learner": state,
            "actor_optimizer": learner.actor_optimizer.state_dict(),
            "tracking_optimizer": learner.tracking_optimizer.state_dict(),
            "force_optimizer": learner.force_optimizer.state_dict(),
            "alpha_optimizer": learner.alpha_optimizer.state_dict(),
        },
        CHECKPOINT,
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "K30 current-policy coverage continuation; diagnostic only",
        "runtime_seconds": float(time.perf_counter() - started),
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "continuation": {
            "episode_count": len(rows),
            "decision_count": sum(row["decision_count"] for row in rows),
            "joint_update_count": len(updates),
            "replay_size": len(replay),
            "phase_counts": phase_counts,
            "training_gaze_sources": sorted(CONTINUATION_GAZE_SOURCES),
            "target_entropy_fraction": float(learner.target_entropy_fraction),
            "final_alpha": float(learner.alpha.detach()),
            "final_entropy": float(updates[-1].entropy),
        },
        "integrity_gates": gates,
        "training_episodes": rows,
        "validation": validation,
        "validation_summary": {
            "previous_false_feasible_count": 9,
            **validation_summary,
        },
        "final_critic_diagnostics": critic_diagnostics,
        "model_retained": False,
        "diagnostic_checkpoint": str(CHECKPOINT.resolve()),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (SOURCE_CHECKPOINT, SOURCE_REPORT, CONTRACT, LEDGER, Path(__file__))
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run()
    print(json.dumps({"report": str(REPORT), "validation_summary": report["validation_summary"], "integrity_gates": report["integrity_gates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
