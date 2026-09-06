"""Persist ordered frozen-policy traces for the task-first discrete pilot."""

from __future__ import annotations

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

from train_task_first_discrete_closed_loop_pilot_v10 import (  # noqa: E402
    HISTORY_STEPS,
    PAPER_AAN_TRACE_SCHEMA,
    RESIDUAL_GRID,
    TOLERANCE_M,
    VALIDATION_EPISODES,
    VALIDATION_SCENARIO_NAMESPACE,
    VALIDATION_SCHEDULER_SEED,
    _env,
    _decision_trace_row,
    _episode_summary,
    _normalized_grid,
    _ordered_trace_complete,
)
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import TaskFirstDiscreteSAC  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import decisions_per_episode  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
SOURCE_REPORT = ROOT / "reports" / "E1_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT.json"
SOURCE_MODEL = (
    ROOT / "reports" / "E1_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT.model.pt"
)
REPORT = (
    ROOT
    / "reports"
    / "E1_TASK_FIRST_DISCRETE_CLOSED_LOOP_PILOT_ORDERED_TRACE.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_learner(config: V10EnvConfig) -> TaskFirstDiscreteSAC:
    payload = torch.load(SOURCE_MODEL, map_location="cpu", weights_only=False)
    expected = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "history_steps": HISTORY_STEPS,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(f"model compatibility mismatch for {key}")
    if not np.array_equal(np.asarray(payload["residual_grid"]), RESIDUAL_GRID):
        raise RuntimeError("model residual grid does not match the trace contract")
    learner = TaskFirstDiscreteSAC(13, len(RESIDUAL_GRID), seed=0)
    state = payload["learner"]
    learner.actor.load_state_dict(state["actor"])
    learner.tracking_critics.load_state_dict(state["tracking_critics"])
    learner.force_critics.load_state_dict(state["force_critics"])
    learner.target_tracking_critics.load_state_dict(
        state["target_tracking_critics"]
    )
    learner.target_force_critics.load_state_dict(state["target_force_critics"])
    learner.log_alpha.data.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    return learner


def _decision_details(
    learner: TaskFirstDiscreteSAC,
    snapshot: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    observations, previous_actions, valid = snapshot
    tensors = (
        torch.as_tensor(observations, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(previous_actions, dtype=torch.long).unsqueeze(0),
        torch.as_tensor(valid, dtype=torch.float32).unsqueeze(0),
    )
    with torch.no_grad():
        logits = learner.actor(*tensors)
        tracking, force = learner._policy_values(*tensors, targets=False)
        probabilities, _, has_feasible, fallback = learner._masked_policy(
            logits, tracking, force
        )
        feasible = learner.feasible_mask(tracking)
        selected = int(torch.argmax(probabilities, dim=-1).item())
    return {
        "history_observations": observations.astype(float).tolist(),
        "history_previous_action_indices": previous_actions.astype(int).tolist(),
        "history_valid": valid.astype(int).tolist(),
        "current_observation": observations[np.flatnonzero(valid)[-1]].astype(float).tolist(),
        "actor_logits": logits[0].cpu().numpy().astype(float).tolist(),
        "actor_probabilities": probabilities[0].cpu().numpy().astype(float).tolist(),
        "predicted_tracking_violation_fraction": (
            tracking[0].cpu().numpy().astype(float).tolist()
        ),
        "predicted_mean_robot_force_n": force[0].cpu().numpy().astype(float).tolist(),
        "predicted_feasible_mask": feasible[0].cpu().numpy().astype(bool).tolist(),
        "has_predicted_feasible_action": bool(has_feasible.item()),
        "fallback_action_index": int(fallback.item()),
        "selected_action_index": selected,
        "selected_delta_k": float(RESIDUAL_GRID[selected]),
    }


def _trace_episode(
    env: Any,
    learner: TaskFirstDiscreteSAC,
    normalized_grid: np.ndarray,
    *,
    episode_index: int,
    reset_seed: int | None,
) -> dict[str, Any]:
    observation, reset_info = env.reset(seed=reset_seed)
    history = OrderedHistory(13, len(RESIDUAL_GRID), HISTORY_STEPS)
    history.append(observation, None)
    decisions: list[dict[str, Any]] = []
    all_errors: list[float] = []
    all_forces: list[float] = []
    residuals: list[float] = []
    force_limit_count = 0
    terminated = False
    truncated = False
    for decision_index in range(decisions_per_episode(env.unwrapped.cfg)):
        start_observation = np.asarray(observation, dtype=np.float64).copy()
        details = _decision_details(learner, history.snapshot())
        selected = int(details["selected_action_index"])
        observation, macro_reward, terminated, truncated, info = env.step(
            normalized_grid[selected]
        )
        block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
        block_forces = np.asarray(info["macro_robot_forces_n"], dtype=np.float64)
        executed_delta_k = float(np.asarray(info["policy_action"])[0])
        if not np.isclose(executed_delta_k, RESIDUAL_GRID[selected], atol=1e-7):
            raise RuntimeError("executed residual differs from the selected action")
        trace_row = _decision_trace_row(
            config=env.unwrapped.cfg,
            decision_index=decision_index,
            start_observation=start_observation,
            next_observation=observation,
            action_index=selected,
            macro_reward=macro_reward,
            info=info,
            block_errors=block_errors,
            block_forces=block_forces,
            selection_mode="frozen_learned_policy",
        )
        trace_row.update(details)
        decisions.append(trace_row)
        all_errors.extend(block_errors.tolist())
        all_forces.extend(block_forces.tolist())
        residuals.append(executed_delta_k)
        force_limit_count += int(info["macro_robot_force_limit_count"])
        history.append(observation, selected)
        if terminated or truncated:
            break
    summary = _episode_summary(
        episode_index=episode_index,
        reset_info=reset_info,
        errors=all_errors,
        forces=all_forces,
        residuals=residuals,
        terminated=terminated,
        truncated=truncated,
        force_limit_count=force_limit_count,
        decision_trace=decisions,
    )
    first_qualified = next(
        (
            row["decision_index"]
            for row in decisions
            if row["block_median_tracking_error_m"] <= TOLERANCE_M
        ),
        None,
    )
    for row in decisions:
        row["task_phase"] = (
            "recovery"
            if first_qualified is None or row["decision_index"] < first_qualified
            else "first_qualified"
            if row["decision_index"] == first_qualified
            else "maintenance"
        )
    return {
        "episode_index": episode_index,
        "initial_phase_rad": float(reset_info["initial_phase_rad"]),
        "episode_seed": int(reset_info["training_episode_seed"]),
        "gaze_source_sequence_index": int(
            reset_info["training_gaze_source_sequence_index"]
        ),
        "gaze_source_start_index": int(
            reset_info["training_gaze_source_start_index"]
        ),
        "first_qualified_decision_index": first_qualified,
        "summary": summary,
        "decisions": decisions,
    }


def _matches_original(
    traced: dict[str, Any], original: dict[str, Any]
) -> bool:
    scalar_keys = (
        "mean_tracking_error_m",
        "median_tracking_error_m",
        "maximum_tracking_error_m",
        "mean_robot_force_n",
        "recovery_time_seconds",
        "post_recovery_median_tracking_error_m",
        "post_recovery_mean_robot_force_n",
    )
    return bool(
        traced["episode_seed"] == original["episode_seed"]
        and traced["gaze_source_sequence_index"]
        == original["gaze_source_sequence_index"]
        and traced["gaze_source_start_index"]
        == original["gaze_source_start_index"]
        and all(
            np.isclose(
                float(traced["summary"][key]),
                float(original[key]),
                atol=1e-12,
                rtol=1e-12,
            )
            for key in scalar_keys
        )
    )


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"ordered trace report already exists: {REPORT}")
    for path in (CONFIG, SOURCE_MODEL, SOURCE_REPORT):
        if not path.exists():
            raise FileNotFoundError(path)
    torch.set_num_threads(1)
    started = time.perf_counter()
    model_hash_before = _sha256(SOURCE_MODEL)
    source_report = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    config = V10EnvConfig.from_yaml(CONFIG)
    learner = _load_learner(config)
    update_count_before = learner.update_count
    normalized_grid = _normalized_grid(config)
    env = _env(
        config,
        scheduler_seed=VALIDATION_SCHEDULER_SEED,
        seed_namespace=VALIDATION_SCENARIO_NAMESPACE,
        gaze_trials=set(range(48, 48 + VALIDATION_EPISODES)),
    )
    episodes = []
    try:
        for episode_index in range(VALIDATION_EPISODES):
            episodes.append(
                _trace_episode(
                    env,
                    learner,
                    normalized_grid,
                    episode_index=episode_index,
                    reset_seed=(
                        VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
                    ),
                )
            )
    finally:
        env.close()
    original_episodes = source_report["validation"]["learned"]["episodes"]
    reproduction = [
        _matches_original(traced, original)
        for traced, original in zip(episodes, original_episodes, strict=True)
    ]
    model_hash_after = _sha256(SOURCE_MODEL)
    gates = {
        "four_complete_finite_sessions": bool(
            len(episodes) == VALIDATION_EPISODES
            and all(
                row["summary"]["completed_by_time_limit"]
                and row["summary"]["finite"]
                and not row["summary"]["numerical_failure"]
                for row in episodes
            )
        ),
        "fifty_decisions_and_twenty_five_samples_per_block": bool(
            _ordered_trace_complete(
                [{"decision_trace": row["decisions"]} for row in episodes]
            )
        ),
        "ordered_action_trace_present": bool(
            all(
                [decision["decision_index"] for decision in row["decisions"]]
                == list(range(50))
                for row in episodes
            )
        ),
        "aggregate_reproduces_original_validation": bool(all(reproduction)),
        "zero_network_updates": learner.update_count == update_count_before,
        "source_model_hash_unchanged": model_hash_before == model_hash_after,
    }
    report = {
        "project": "V10",
        "paper_aan_trace_schema": PAPER_AAN_TRACE_SCHEMA,
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "frozen task-first discrete policy ordered validation trace",
        "network_updates": 0,
        "source_model": str(SOURCE_MODEL.resolve()),
        "source_model_sha256": model_hash_before,
        "source_report": str(SOURCE_REPORT.resolve()),
        "source_report_sha256": _sha256(SOURCE_REPORT),
        "residual_grid": RESIDUAL_GRID.tolist(),
        "decision_interval_seconds": 0.5,
        "physical_sample_interval_seconds": 0.02,
        "reproduction_by_episode": reproduction,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "episodes": episodes,
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                CONFIG,
                ROOT / "src" / "v10_candidates" / "task_first_discrete_sac.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    key for key, value in report["gates"].items() if not value
                ],
                "runtime_seconds": report["runtime_seconds"],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
