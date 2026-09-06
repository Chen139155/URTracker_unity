"""Collect the approved balanced held-out transitions for frozen Critic validation."""

from __future__ import annotations

import copy
from dataclasses import replace
from datetime import datetime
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

import audit_k30_qualified_only_actor_loss_path_v10 as actor_audit  # noqa: E402
import diagnose_k30_therapeutic_critic_attribution_v10 as attribution  # noqa: E402
import train_k30_nine_patient_shared_policy_pilot_v10 as previous  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_k30_therapeutic_return_response_coverage_pilot_v10 as therapeutic  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    action_conditioned_training_scenarios,
)
from v10_candidates.cost_bearing_replay import TrackingCostActionRepeatWrapper  # noqa: E402
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import compute_therapeutic_reward  # noqa: E402
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.complete_session import decision_repeat_steps, decisions_per_episode  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_K30_BALANCED_HELDOUT_CRITIC_VALIDATION_CONTRACT.md"
REPORT = ROOT / "reports" / "E1_K30_BALANCED_HELDOUT_CRITIC_VALIDATION.json"
SOURCE_REPORT = actor_audit.SOURCE_REPORT
SOURCE_CHECKPOINT = actor_audit.SOURCE_CHECKPOINT
ATTRIBUTION_REPORT = attribution.REPORT

COLLECTION_SEED = 2026080920
SCHEDULER_SEED = 2026080921
SCENARIO_NAMESPACE = 2026080922
GAZE_SOURCE = 60
EPISODE_SECONDS = 24.0
EXPECTED_EPISODES = 9
EXPECTED_DECISIONS_PER_EPISODE = 48
EXPECTED_PHYSICAL_SAMPLES_PER_EPISODE = 1200


def _action_schedule() -> np.ndarray:
    blocks = []
    for block_index in range(6):
        rng = np.random.default_rng(
            np.random.SeedSequence([COLLECTION_SEED, block_index])
        )
        blocks.append(rng.permutation(len(base.RESIDUAL_GRID)))
    schedule = np.concatenate(blocks).astype(np.int64)
    if len(schedule) != EXPECTED_DECISIONS_PER_EPISODE:
        raise RuntimeError("balanced schedule has the wrong length")
    if not np.array_equal(
        np.bincount(schedule, minlength=len(base.RESIDUAL_GRID)),
        np.full(len(base.RESIDUAL_GRID), 6, dtype=np.int64),
    ):
        raise RuntimeError("balanced schedule does not contain six of each action")
    return schedule


def _scenarios():
    return action_conditioned_training_scenarios(
        abilities=previous.ABILITIES,
        response_branches=previous.BRANCHES,
        phases_rad=(0.0,),
        periods_seconds=(previous.PERIOD_SECONDS,),
        initial_tracking_error_m=previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=SCENARIO_NAMESPACE,
    )


def _environment(config):
    wrapped = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=SCHEDULER_SEED,
        scenarios=_scenarios(),
        allowed_gaze_trials={GAZE_SOURCE},
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        wrapped,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision,
            repeat_steps,
        ),
        record_paper_physical_trace=True,
    )


def _learner_hashes(learner) -> dict[str, str]:
    return {
        "actor": actor_audit._module_hash(learner.actor),
        "tracking_critics": actor_audit._module_hash(learner.tracking_critics),
        "therapeutic_critics": actor_audit._module_hash(learner.force_critics),
        "target_tracking_critics": actor_audit._module_hash(learner.target_tracking_critics),
        "target_therapeutic_critics": actor_audit._module_hash(learner.target_force_critics),
        "log_alpha": str(float(learner.log_alpha.detach())),
    }


def _collect(config, normalized_grid: np.ndarray) -> list[dict[str, Any]]:
    schedule = _action_schedule()
    env = _environment(config)
    episodes: list[dict[str, Any]] = []
    try:
        for episode_index in range(EXPECTED_EPISODES):
            observation, reset_info = env.reset(
                seed=SCHEDULER_SEED if episode_index == 0 else None
            )
            history = OrderedHistory(
                int(env.observation_space.shape[0]),
                len(base.RESIDUAL_GRID),
                previous.HISTORY_STEPS,
            )
            history.append(observation, None)
            errors: list[float] = []
            forces: list[float] = []
            residuals: list[float] = []
            decision_trace: list[dict[str, Any]] = []
            force_limit_count = 0
            terminated = False
            truncated = False

            for decision_index, action_index in enumerate(schedule):
                start_observation = np.asarray(observation, dtype=np.float64).copy()
                next_observation, environment_reward, terminated, truncated, info = env.step(
                    normalized_grid[int(action_index)]
                )
                block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
                block_forces = np.asarray(info["macro_robot_forces_n"], dtype=np.float64)
                executed_delta_k = float(np.asarray(info["policy_action"])[0])
                previous_delta_k = (
                    float(decision_trace[-1]["executed_delta_k"])
                    if decision_trace
                    else 0.0
                )
                patient_impulse = float(
                    info["macro_patient_active_task_support_impulse_n_s"]
                )
                robot_impulse = float(info["macro_robot_task_support_impulse_n_s"])
                therapeutic_reward = compute_therapeutic_reward(
                    patient_task_support_impulse_n_s=patient_impulse,
                    robot_task_support_impulse_n_s=robot_impulse,
                    executed_delta_k=executed_delta_k,
                    previous_executed_delta_k=previous_delta_k,
                )
                trace_row = base._decision_trace_row(
                    config=config,
                    decision_index=decision_index,
                    start_observation=start_observation,
                    next_observation=next_observation,
                    action_index=int(action_index),
                    macro_reward=environment_reward,
                    info=info,
                    block_errors=block_errors,
                    block_forces=block_forces,
                    selection_mode="balanced_heldout_execution",
                )
                trace_row["therapeutic_reward"] = therapeutic_reward
                trace_row["therapeutic_reward_components"] = therapeutic._reward_components(
                    patient_impulse=patient_impulse,
                    robot_impulse=robot_impulse,
                    executed_delta_k=executed_delta_k,
                    previous_delta_k=previous_delta_k,
                )
                trace_row["previous_executed_delta_k"] = previous_delta_k
                decision_trace.append(trace_row)

                history.append(next_observation, int(action_index))
                observation = next_observation
                errors.extend(block_errors.tolist())
                forces.extend(block_forces.tolist())
                residuals.append(executed_delta_k)
                force_limit_count += int(info["macro_robot_force_limit_count"])
                if terminated or truncated:
                    break

            episode = base._episode_summary(
                episode_index=episode_index,
                reset_info=reset_info,
                errors=errors,
                forces=forces,
                residuals=residuals,
                terminated=terminated,
                truncated=truncated,
                force_limit_count=force_limit_count,
                decision_trace=decision_trace,
            )
            episode["training_scenario_id"] = int(reset_info["training_scenario_id"])
            episode["training_scenario_group_id"] = int(
                reset_info["training_scenario_group_id"]
            )
            episode["cell_key"] = previous._cell_key(
                float(reset_info["episode_initial_ability"]),
                str(reset_info["training_response_branch"]),
            )
            episode["candidate_response_audit"] = therapeutic._response_episode_audit(
                episode
            )
            episodes.append(episode)
    finally:
        env.close()
    return episodes


def _trace_integrity(episodes: list[dict[str, Any]]) -> dict[str, bool]:
    cells = [episode["cell_key"] for episode in episodes]
    episode_action_counts = []
    reward_reproduces = True
    paper_trace_complete = True
    for episode in episodes:
        counts = np.zeros(len(base.RESIDUAL_GRID), dtype=np.int64)
        for row in episode["decision_trace"]:
            counts[int(row["requested_action_index"])] += 1
            recomputed = compute_therapeutic_reward(
                patient_task_support_impulse_n_s=float(
                    row["block_patient_active_task_support_impulse_n_s"]
                ),
                robot_task_support_impulse_n_s=float(
                    row["block_robot_task_support_impulse_n_s"]
                ),
                executed_delta_k=float(row["executed_delta_k"]),
                previous_executed_delta_k=float(row["previous_executed_delta_k"]),
            )
            reward_reproduces &= bool(
                np.isclose(recomputed, row["therapeutic_reward"], rtol=0.0, atol=1e-12)
            )
            paper_trace_complete &= bool(
                len(row.get("paper_physical_trace", [])) == 25
                and row.get("paper_physical_trace_schema")
            )
        episode_action_counts.append(counts)

    return {
        "exact_nine_unique_patient_cells": len(episodes) == EXPECTED_EPISODES
        and len(set(cells)) == EXPECTED_EPISODES,
        "all_episodes_complete_finite": all(
            episode["completed_by_time_limit"]
            and episode["finite"]
            and not episode["numerical_failure"]
            for episode in episodes
        ),
        "exact_48_decisions_per_episode": all(
            episode["decision_count"] == EXPECTED_DECISIONS_PER_EPISODE
            for episode in episodes
        ),
        "exact_1200_physical_samples_per_episode": all(
            episode["physical_step_count"] == EXPECTED_PHYSICAL_SAMPLES_PER_EPISODE
            for episode in episodes
        ),
        "six_executions_per_action_per_cell": all(
            np.array_equal(counts, np.full(len(base.RESIDUAL_GRID), 6))
            for counts in episode_action_counts
        ),
        "gaze_source_exactly_60": all(
            episode["gaze_source_sequence_index"] == GAZE_SOURCE for episode in episodes
        ),
        "phase_exactly_zero": all(
            float(episode["initial_phase_rad"]) == 0.0 for episode in episodes
        ),
        "shared_episode_seed": len({episode["episode_seed"] for episode in episodes}) == 1,
        "shared_scenario_group": len(
            {episode["training_scenario_group_id"] for episode in episodes}
        )
        == 1,
        "ordered_decision_trace_complete": base._ordered_trace_complete(episodes),
        "paper_physical_trace_complete": paper_trace_complete,
        "therapeutic_reward_reproduces_exactly": reward_reproduces,
        "no_robot_force_limit": all(
            episode["robot_force_limit_count"] == 0 for episode in episodes
        ),
    }


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError("refusing to overwrite balanced held-out validation")
    torch.set_num_threads(1)
    started = time.perf_counter()
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    prior_attribution = json.loads(ATTRIBUTION_REPORT.read_text(encoding="utf-8"))
    checkpoint = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    learner = actor_audit._load_frozen_learner(checkpoint)
    hashes_before = _learner_hashes(learner)

    config = replace(k30._temporary_k30_config(), episode_seconds=EPISODE_SECONDS)
    normalized_grid = base._normalized_grid(config)
    if decisions_per_episode(config) != EXPECTED_DECISIONS_PER_EPISODE:
        raise RuntimeError("24-second config does not produce 48 decisions")
    if len(_scenarios()) != EXPECTED_EPISODES:
        raise RuntimeError("patient grid does not contain nine scenarios")
    episodes = _collect(config, normalized_grid)
    integrity = _trace_integrity(episodes)

    reconstructed = attribution._reconstruct(episodes)
    critic_summary, _ = attribution._evaluate_split(learner, reconstructed)
    action_landscape = attribution._qualified_landscape(learner, reconstructed)
    hashes_after = _learner_hashes(learner)
    integrity["frozen_learner_hashes_unchanged"] = hashes_before == hashes_after
    integrity["zero_network_updates"] = int(learner.update_count) == int(
        checkpoint["learner"]["update_count"]
    )
    integrity["all_integrity_gates_passed"] = all(integrity.values())

    assert_patient_specific_primary_gates({})
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "balanced held-out executed-action Critic validation; diagnostic only",
        "configuration_revision": source["configuration_revision"],
        "observation_contract": source["observation_contract"],
        "observation_profile": source["observation_profile"],
        "action_contract": source["action_contract"],
        "action_profile": source["action_profile"],
        "contract": str(CONTRACT.relative_to(ROOT)),
        "random_seeds": {
            "collection": COLLECTION_SEED,
            "scheduler": SCHEDULER_SEED,
            "scenario_namespace": SCENARIO_NAMESPACE,
            "gaze_source": GAZE_SOURCE,
        },
        "source_hashes": {
            "config_sha256": base._sha256(k30.CONFIG),
            "contract_sha256": base._sha256(CONTRACT),
            "runner_sha256": base._sha256(Path(__file__)),
            "source_report_sha256": base._sha256(SOURCE_REPORT),
            "source_checkpoint_sha256": base._sha256(SOURCE_CHECKPOINT),
            "prior_attribution_sha256": base._sha256(ATTRIBUTION_REPORT),
        },
        "configuration": {
            "base_k_n_per_m": config.base_k_n_per_m,
            "base_d_n_s_per_m": config.base_d_n_s_per_m,
            "base_m_kg": config.base_m_kg,
            "action_grid_delta_k": base.RESIDUAL_GRID.tolist(),
            "observation_dimension": int(learner.observation_dim),
            "history_steps": previous.HISTORY_STEPS,
            "history_seconds": 4.0,
            "decision_seconds": 0.5,
            "episode_seconds": EPISODE_SECONDS,
            "initial_tracking_error_m": previous.INITIAL_ERROR_M,
            "initial_phase_rad": 0.0,
            "trajectory_period_seconds": previous.PERIOD_SECONDS,
            "abilities": list(previous.ABILITIES),
            "response_branches": [branch.value for branch in previous.BRANCHES],
            "action_schedule_indices": _action_schedule().tolist(),
            "action_count_per_episode": [6] * len(base.RESIDUAL_GRID),
            "gamma": float(learner.gamma),
            "alpha": float(learner.alpha.detach()),
        },
        "bellman_target": "(1-gamma)*therapeutic_reward + gamma*(1-terminated)*target_policy_expected_return",
        "collection": {
            "episode_count": len(episodes),
            "decision_count": int(sum(e["decision_count"] for e in episodes)),
            "physical_sample_count": int(sum(e["physical_step_count"] for e in episodes)),
            "cell_action_counts": {
                episode["cell_key"]: np.bincount(
                    [row["requested_action_index"] for row in episode["decision_trace"]],
                    minlength=len(base.RESIDUAL_GRID),
                ).astype(int).tolist()
                for episode in episodes
            },
            "response_coverage": therapeutic._response_coverage(episodes),
            "episodes": episodes,
        },
        "frozen_critic_validation": critic_summary,
        "frozen_qualified_action_landscape": action_landscape,
        "prior_learned_policy_validation_reference": prior_attribution[
            "held_out_validation"
        ]["overall"],
        "frozen_parameter_hashes_before": hashes_before,
        "frozen_parameter_hashes_after": hashes_after,
        "integrity_gates": integrity,
        "all_integrity_gates_passed": bool(integrity["all_integrity_gates_passed"]),
        "environment_steps": int(sum(e["physical_step_count"] for e in episodes)),
        "actor_updates": 0,
        "critic_updates": 0,
        "alpha_updates": 0,
        "model_retained_for_deployment": False,
        "runtime_seconds": float(time.perf_counter() - started),
        "next_step_policy": "stop after diagnostic; no automatic scientific rerun or parameter change",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run()
    overall = report["frozen_critic_validation"]["overall"]
    landscape = report["frozen_qualified_action_landscape"]
    print(json.dumps({
        "all_integrity_gates_passed": report["all_integrity_gates_passed"],
        "episode_count": report["collection"]["episode_count"],
        "decision_count": report["collection"]["decision_count"],
        "qmin_mae": overall["qmin_mae"],
        "qmin_target_correlation": overall["qmin_target_correlation"],
        "twin_argmax_agreement_rate": landscape["twin_feasible_argmax_agreement_rate"],
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))
    return 0 if report["all_integrity_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
