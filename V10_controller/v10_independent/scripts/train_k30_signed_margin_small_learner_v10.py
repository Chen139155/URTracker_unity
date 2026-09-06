"""Run the approved signed-margin tracking-Critic mechanism test."""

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
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402


SOURCE_BASE_REPORT = ROOT / "reports" / "E1_K30_TRACKING_BLOCK_CLOSED_LOOP_VALIDATION.json"
SOURCE_CONTINUATION_REPORT = ROOT / "reports" / "E1_K30_CURRENT_POLICY_COVERAGE_CONTINUATION.json"
SOURCE_CHECKPOINT = ROOT / "reports" / "E1_K30_CURRENT_POLICY_COVERAGE_CONTINUATION.training_checkpoint.pt"
CONTRACT = ROOT / "docs" / "V10_K30_SIGNED_MARGIN_SMALL_LEARNER_CONTRACT.md"
LEDGER = ROOT / "docs" / "V10_K30_SIGNED_MARGIN_SMALL_LEARNER_DECISION_LEDGER.md"
REPORT = ROOT / "reports" / "E1_K30_SIGNED_MARGIN_SMALL_LEARNER.json"
CHECKPOINT = ROOT / "reports" / "E1_K30_SIGNED_MARGIN_SMALL_LEARNER.training_checkpoint.pt"

TRAIN_SEED = 2026080921
UPDATES = 2000
BATCH_SIZE = 64
REPLAY_CAPACITY = 4096


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _clone_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


def _state_exact(module: torch.nn.Module, expected: dict[str, torch.Tensor]) -> bool:
    actual = module.state_dict()
    return actual.keys() == expected.keys() and all(
        torch.equal(actual[key], expected[key]) for key in actual
    )


def _load_frozen_components(config: Any) -> tuple[Any, dict[str, Any]]:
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
            raise RuntimeError(f"source checkpoint {key} mismatch")
    learner = base.TaskFirstDiscreteSAC(
        observation_dim=13,
        action_count=len(base.RESIDUAL_GRID),
        seed=TRAIN_SEED,
        gamma=config.reward_discount_gamma_per_decision,
        secondary_objective="maximum_patient_active_task_support",
    )
    state = checkpoint["learner"]
    learner.actor.load_state_dict(state["actor"])
    learner.force_critics.load_state_dict(state["force_critics"])
    learner.target_force_critics.load_state_dict(state["target_force_critics"])
    learner.log_alpha.data.copy_(state["log_alpha"])
    return learner, checkpoint


def _source_episodes() -> list[dict[str, Any]]:
    first = json.loads(SOURCE_BASE_REPORT.read_text(encoding="utf-8"))
    continuation = json.loads(SOURCE_CONTINUATION_REPORT.read_text(encoding="utf-8"))
    episodes = [*first["training"]["episodes"], *continuation["training_episodes"]]
    if len(episodes) != 56:
        raise RuntimeError(f"expected 56 source episodes, got {len(episodes)}")
    return episodes


def _reconstruct_replay() -> tuple[Any, list[dict[str, Any]]]:
    replay = base.TaskFirstHistoryTransitionReplay(
        13,
        len(base.RESIDUAL_GRID),
        base.HISTORY_STEPS,
        capacity=REPLAY_CAPACITY,
        seed=TRAIN_SEED,
    )
    records: list[dict[str, Any]] = []
    for episode in _source_episodes():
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
            margin = float(
                row["block_median_tracking_error_m"] / base.TOLERANCE_M - 1.0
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
                tracking_signed_median_margin=margin,
                mean_robot_force_n=float(row["block_mean_robot_force_n"]),
                mean_patient_active_task_support_n=float(
                    row["block_mean_patient_active_task_support_n"]
                ),
            )
            records.append(
                {
                    "observations": state[0].copy(),
                    "previous_actions": state[1].copy(),
                    "valid": state[2].copy(),
                    "action": action_index,
                    "target": margin,
                    "gaze_source": int(episode["gaze_source_sequence_index"]),
                }
            )
            history = next_history
    if len(replay) != 2800 or len(records) != 2800:
        raise RuntimeError("signed-margin replay reconstruction is incomplete")
    return replay, records


def _predictions(learner: Any, records: list[dict[str, Any]]) -> np.ndarray:
    predictions: list[np.ndarray] = []
    for start in range(0, len(records), 256):
        chunk = records[start : start + 256]
        tensors = (
            torch.as_tensor(
                np.stack([row["observations"] for row in chunk]), dtype=torch.float32
            ),
            torch.as_tensor(
                np.stack([row["previous_actions"] for row in chunk]), dtype=torch.long
            ),
            torch.as_tensor(
                np.stack([row["valid"] for row in chunk]), dtype=torch.float32
            ),
        )
        actions = torch.as_tensor([row["action"] for row in chunk], dtype=torch.long)
        with torch.no_grad():
            values = learner._tracking_values(learner.tracking_critics(*tensors))
            chosen = values.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        predictions.append(chosen.cpu().numpy())
    return np.concatenate(predictions).astype(np.float64)


def _fit_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    correlation = (
        float(np.corrcoef(predictions, targets)[0, 1])
        if np.std(predictions) > 0.0 and np.std(targets) > 0.0
        else None
    )
    return {
        "count": int(targets.size),
        "mean_absolute_error": float(np.mean(np.abs(predictions - targets))),
        "root_mean_squared_error": float(
            np.sqrt(np.mean((predictions - targets) ** 2))
        ),
        "correlation": correlation,
        "sign_error_count": int(np.sum((predictions <= 0.0) != (targets <= 0.0))),
        "predicted_mean": float(np.mean(predictions)),
        "target_mean": float(np.mean(targets)),
    }


def _train_tracking_only(learner: Any, replay: Any) -> list[float]:
    torch.manual_seed(TRAIN_SEED)
    losses: list[float] = []
    for _ in range(UPDATES):
        data = replay.sample(BATCH_SIZE).tensors()
        actions = data["actions"]
        target = learner._tracking_target(data)
        loss = learner._chosen_loss(
            learner.tracking_critics,
            data,
            actions,
            target,
            lambda value: value,
        )
        learner._optimize(loss, learner.tracking_optimizer, learner.tracking_critics)
        with torch.no_grad():
            for source, target_parameter in zip(
                learner.tracking_critics.parameters(),
                learner.target_tracking_critics.parameters(),
                strict=True,
            ):
                target_parameter.mul_(1.0 - learner.tau).add_(
                    source, alpha=learner.tau
                )
        value = float(loss.detach())
        if not np.isfinite(value):
            raise RuntimeError("tracking-only update became non-finite")
        losses.append(value)
    return losses


def _all_action_predictions(learner: Any, history: OrderedHistory) -> np.ndarray:
    observations, previous_actions, valid = history.snapshot()
    tensors = (
        torch.as_tensor(observations, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(previous_actions, dtype=torch.long).unsqueeze(0),
        torch.as_tensor(valid, dtype=torch.float32).unsqueeze(0),
    )
    with torch.no_grad():
        values = learner._tracking_values(learner.tracking_critics(*tensors))
    return values.squeeze(0).cpu().numpy().astype(np.float64)


def _identical_history_branches(
    config: Any, learner: Any, normalized_grid: np.ndarray
) -> tuple[list[dict[str, Any]], bool]:
    source = json.loads(SOURCE_CONTINUATION_REPORT.read_text(encoding="utf-8"))
    expected_episodes = source["validation"]["episodes"]
    env = base._env(
        config,
        scheduler_seed=base.VALIDATION_SCHEDULER_SEED,
        seed_namespace=base.VALIDATION_SCENARIO_NAMESPACE,
        gaze_trials=set(range(48, 48 + base.VALIDATION_EPISODES)),
    )
    rows: list[dict[str, Any]] = []
    reproduced = True
    try:
        for episode_index, expected_episode in enumerate(expected_episodes):
            observation, _ = env.reset(
                seed=base.VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
            )
            history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
            history.append(observation, None)
            for decision_index, expected in enumerate(expected_episode["decision_trace"]):
                reproduced &= bool(
                    np.allclose(
                        observation,
                        np.asarray(expected["start_observation"], dtype=np.float64),
                        atol=1.0e-8,
                        rtol=0.0,
                    )
                )
                action_index = int(expected["requested_action_index"])
                if (
                    expected["policy_decision"]["selection_branch"]
                    == "tracking_recovery_fallback"
                ):
                    branch_source = copy.deepcopy(env)
                    predictions = _all_action_predictions(learner, history)
                    new_action = learner.act(*history.snapshot(), deterministic=True)
                    outcomes: list[dict[str, Any]] = []
                    for candidate_index in range(len(base.RESIDUAL_GRID)):
                        branch = copy.deepcopy(branch_source)
                        _, _, _, _, info = branch.step(normalized_grid[candidate_index])
                        errors = np.asarray(
                            info["macro_tracking_errors_m"], dtype=np.float64
                        )
                        outcomes.append(
                            {
                                "action_index": candidate_index,
                                "delta_k": float(base.RESIDUAL_GRID[candidate_index]),
                                "actual_signed_median_margin": float(
                                    np.median(errors) / base.TOLERANCE_M - 1.0
                                ),
                                "actual_fraction_above_20mm": float(
                                    np.mean(errors > base.TOLERANCE_M)
                                ),
                                "tracking_error_trace_m": errors.tolist(),
                            }
                        )
                        branch.close()
                    branch_source.close()
                    rows.append(
                        {
                            "episode_index": episode_index,
                            "decision_index": decision_index,
                            "old_action_index": action_index,
                            "old_delta_k": float(base.RESIDUAL_GRID[action_index]),
                            "new_action_index": int(new_action),
                            "new_delta_k": float(base.RESIDUAL_GRID[new_action]),
                            "predicted_signed_median_margins": predictions.tolist(),
                            "old_selected_actual_margin": outcomes[action_index][
                                "actual_signed_median_margin"
                            ],
                            "new_selected_actual_margin": outcomes[new_action][
                                "actual_signed_median_margin"
                            ],
                            "best_actual_margin": min(
                                row["actual_signed_median_margin"] for row in outcomes
                            ),
                            "candidate_outcomes": outcomes,
                        }
                    )
                observation, _, terminated, truncated, info = env.step(
                    normalized_grid[action_index]
                )
                reproduced &= bool(
                    np.allclose(
                        np.asarray(info["macro_tracking_errors_m"], dtype=np.float64),
                        np.asarray(expected["tracking_error_trace_m"], dtype=np.float64),
                        atol=1.0e-8,
                        rtol=0.0,
                    )
                )
                history.append(observation, action_index)
                if terminated or truncated:
                    break
    finally:
        env.close()
    if not rows:
        raise RuntimeError("no recorded recovery histories were branched")
    return rows, reproduced


def _excess_area(episodes: list[dict[str, Any]]) -> float:
    return float(
        sum(
            max(float(error) - base.TOLERANCE_M, 0.0)
            / base.TOLERANCE_M
            * 0.02
            for episode in episodes
            for row in episode["decision_trace"]
            for error in row["tracking_error_trace_m"]
        )
    )


def _validation_summary(validation: dict[str, Any]) -> dict[str, Any]:
    episodes = validation["episodes"]
    return {
        "episode_count": len(episodes),
        "all_complete_finite": all(
            row["completed_by_time_limit"]
            and row["finite"]
            and not row["numerical_failure"]
            and row["robot_force_limit_count"] == 0
            for row in episodes
        ),
        "all_recovered": all(row["recovered_within_session"] for row in episodes),
        "normalized_excess_error_area_seconds": _excess_area(episodes),
        "median_tracking_error_m": float(
            np.median([row["median_tracking_error_m"] for row in episodes])
        ),
        "maximum_tracking_error_m": float(
            np.max([row["maximum_tracking_error_m"] for row in episodes])
        ),
        "mean_robot_force_n": float(
            np.mean([row["mean_robot_force_n"] for row in episodes])
        ),
        "mean_executed_residual": float(
            np.mean([row["mean_executed_residual"] for row in episodes])
        ),
        "recovery_fallback_decisions": int(
            sum(
                item["policy_decision"]["selection_branch"]
                == "tracking_recovery_fallback"
                for row in episodes
                for item in row["decision_trace"]
            )
        ),
    }


def run() -> dict[str, Any]:
    if REPORT.exists() or CHECKPOINT.exists():
        raise FileExistsError("refusing to overwrite signed-margin artifacts")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = k30._temporary_k30_config()
    normalized_grid = base._normalized_grid(config)
    learner, source_checkpoint = _load_frozen_components(config)
    replay, records = _reconstruct_replay()
    targets = np.asarray([row["target"] for row in records], dtype=np.float64)

    frozen_actor = _clone_state(learner.actor)
    frozen_force = _clone_state(learner.force_critics)
    frozen_target_force = _clone_state(learner.target_force_critics)
    frozen_alpha = learner.log_alpha.detach().clone()
    before = _fit_metrics(_predictions(learner, records), targets)
    losses = _train_tracking_only(learner, replay)
    after = _fit_metrics(_predictions(learner, records), targets)
    frozen_exact = {
        "actor": _state_exact(learner.actor, frozen_actor),
        "patient_support_critics": _state_exact(learner.force_critics, frozen_force),
        "target_patient_support_critics": _state_exact(
            learner.target_force_critics, frozen_target_force
        ),
        "alpha": bool(torch.equal(learner.log_alpha.detach(), frozen_alpha)),
    }
    offline_gates = {
        "exact_replay_size": len(replay) == 2800,
        "exact_update_count": len(losses) == UPDATES,
        "all_losses_finite": bool(np.isfinite(losses).all()),
        "all_frozen_components_bitwise_exact": all(frozen_exact.values()),
        "mae_improved": after["mean_absolute_error"] < before["mean_absolute_error"],
        "sign_errors_reduced": after["sign_error_count"] < before["sign_error_count"],
    }

    branch_rows: list[dict[str, Any]] = []
    branch_summary: dict[str, Any] | None = None
    branch_gates: dict[str, bool] | None = None
    validation: dict[str, Any] | None = None
    validation_summary: dict[str, Any] | None = None
    validation_gates: dict[str, bool] | None = None

    if all(offline_gates.values()):
        branch_rows, reproduced = _identical_history_branches(
            config, learner, normalized_grid
        )
        old_values = np.asarray(
            [row["old_selected_actual_margin"] for row in branch_rows],
            dtype=np.float64,
        )
        new_values = np.asarray(
            [row["new_selected_actual_margin"] for row in branch_rows],
            dtype=np.float64,
        )
        branch_summary = {
            "history_count": len(branch_rows),
            "old_mean_actual_margin": float(np.mean(old_values)),
            "new_mean_actual_margin": float(np.mean(new_values)),
            "old_median_actual_margin": float(np.median(old_values)),
            "new_median_actual_margin": float(np.median(new_values)),
            "new_better_count": int(np.sum(new_values < old_values)),
            "equal_count": int(np.sum(np.isclose(new_values, old_values))),
            "new_worse_count": int(np.sum(new_values > old_values)),
        }
        branch_gates = {
            "source_validation_reproduced": bool(reproduced),
            "all_eight_actions_present": all(
                len(row["candidate_outcomes"]) == len(base.RESIDUAL_GRID)
                for row in branch_rows
            ),
            "mean_actual_margin_strictly_improved": (
                branch_summary["new_mean_actual_margin"]
                < branch_summary["old_mean_actual_margin"]
            ),
            "median_actual_margin_not_worse": (
                branch_summary["new_median_actual_margin"]
                <= branch_summary["old_median_actual_margin"]
            ),
        }

    if branch_gates is not None and all(branch_gates.values()):
        validation = base._evaluate(
            config,
            normalized_grid,
            lambda history: learner.act(*history.snapshot(), deterministic=True),
            name="signed_margin_deterministic_validation",
            diagnostic_learner=learner,
        )
        validation_summary = _validation_summary(validation)
        source = json.loads(SOURCE_CONTINUATION_REPORT.read_text(encoding="utf-8"))
        baseline_area = _excess_area(source["validation"]["episodes"])
        validation_summary["baseline_normalized_excess_error_area_seconds"] = (
            baseline_area
        )
        validation_gates = {
            "complete_finite_without_force_limit": validation_summary[
                "all_complete_finite"
            ],
            "all_sessions_recovered": validation_summary["all_recovered"],
            "excess_error_area_not_worse_than_baseline": (
                validation_summary["normalized_excess_error_area_seconds"]
                <= baseline_area
            ),
            "ordered_traces_complete": base._ordered_trace_complete(
                validation["episodes"]
            ),
        }

    state = learner.state_dict()
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "tracking_target_profile": learner.tracking_target_profile,
            "residual_grid": base.RESIDUAL_GRID,
            "history_steps": base.HISTORY_STEPS,
            "secondary_objective": "maximum_patient_active_task_support",
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "tracking_only_updates": UPDATES,
            "learner": state,
            "tracking_optimizer": learner.tracking_optimizer.state_dict(),
        },
        CHECKPOINT,
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "tracking_target_profile": learner.tracking_target_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "signed-margin single-patient mechanism test; diagnostic only",
        "runtime_seconds": float(time.perf_counter() - started),
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "offline_fit": {
            "seed": TRAIN_SEED,
            "updates": UPDATES,
            "batch_size": BATCH_SIZE,
            "replay_size": len(replay),
            "before": before,
            "after": after,
            "first_loss": losses[0],
            "final_loss": losses[-1],
            "minimum_loss": float(np.min(losses)),
            "frozen_components_exact": frozen_exact,
            "gates": offline_gates,
        },
        "identical_history_branches": {
            "summary": branch_summary,
            "gates": branch_gates,
            "histories": branch_rows,
        },
        "validation": validation,
        "validation_summary": validation_summary,
        "validation_gates": validation_gates,
        "completed_stage": (
            "closed_loop_validation"
            if validation is not None
            else "identical_history_branches"
            if branch_rows
            else "offline_fit"
        ),
        "model_retained": False,
        "diagnostic_checkpoint": str(CHECKPOINT.resolve()),
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                SOURCE_BASE_REPORT,
                SOURCE_CONTINUATION_REPORT,
                SOURCE_CHECKPOINT,
                CONTRACT,
                LEDGER,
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
                "report": str(REPORT),
                "completed_stage": report["completed_stage"],
                "offline_gates": report["offline_fit"]["gates"],
                "branch_summary": report["identical_history_branches"]["summary"],
                "branch_gates": report["identical_history_branches"]["gates"],
                "validation_summary": report["validation_summary"],
                "validation_gates": report["validation_gates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
