"""Run the approved robust balanced recurrent SAC training-side pilot."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_balanced_two_epoch_policy_history_v10 as policy_history  # noqa: E402
import diagnose_training_actor_event_trace_v10 as event_trace  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
import train_balanced_complete_episode_recurrent_sac_v10 as balanced_sac  # noqa: E402
import train_balanced_two_epoch_reduced_entropy_sac_v10 as two_epoch  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.robust_recurrent_sac import (  # noqa: E402
    RobustRecurrentSACLearner,
    StratifiedBalancedEpisodeReplay,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)


CONTRACT = ROOT / "docs" / "V10_ROBUST_BALANCED_RECURRENT_SAC_PILOT_CONTRACT.md"
PHASE0_REPORT = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.json"
PHASE0_DATASET = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.npz"
PHASE0_STATE = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.initial_state.pt"
TRACKING_REFERENCE = ROOT / "reports" / "E1_TRAINING_TRACKING_REFERENCE_AUDIT.json"
EPOCH1_DATASET = ROOT / "reports" / "E1_ROBUST_BALANCED_RECURRENT_SAC_PILOT_EPOCH1.npz"
TRACE_DATASET = ROOT / "reports" / "E1_ROBUST_BALANCED_RECURRENT_SAC_PILOT_TRACES.npz"
REPORT = ROOT / "reports" / "E1_ROBUST_BALANCED_RECURRENT_SAC_PILOT.json"
MODEL = ROOT / "reports" / "E1_ROBUST_BALANCED_RECURRENT_SAC_PILOT.model.pt"
CONFIG = ROOT / "configs" / "v10_default.yaml"
INITIAL_ALPHA = 0.20
UPDATES_PER_PHASE = 1625
BATCH_SIZE = 36
ABILITIES = tuple(float(value) for value in pilot.ABILITIES)
BRANCHES = tuple(str(value) for value in pilot.BRANCHES)
STRATA = tuple(
    f"ability_{ability:.2f}__{branch}"
    for ability in ABILITIES
    for branch in BRANCHES
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stratum(ability: float, branch: str) -> str:
    value = f"ability_{float(ability):.2f}__{branch}"
    if value not in STRATA:
        raise ValueError(f"unknown patient stratum: {value}")
    return value


def _new_replay(
    learner: RobustRecurrentSACLearner,
    config: V10EnvConfig,
    *,
    episode_count: int,
) -> StratifiedBalancedEpisodeReplay:
    return StratifiedBalancedEpisodeReplay(
        learner.observation_dim,
        learner.action_dim,
        expected_episode_count=episode_count,
        expected_strata=STRATA,
        burn_in_steps=pilot.BURN_IN_STEPS,
        unroll_steps=pilot.UNROLL_STEPS,
        expected_episode_steps=decisions_per_episode(config),
        seed=pilot.TRAIN_SEED,
    )


def _add_episode(
    replay: StratifiedBalancedEpisodeReplay,
    arrays: dict[str, np.ndarray],
    index: int,
    *,
    prefix: str,
) -> None:
    replay.add_episode(
        session_id=f"{prefix}-{index}",
        scenario_group_id=_stratum(
            float(arrays["abilities"][index]),
            str(arrays["response_branches"][index]),
        ),
        observations=arrays["observations"][index],
        commanded_actions=arrays["commanded_actions"][index],
        executed_actions=arrays["executed_actions"][index],
        rewards=arrays["rewards"][index],
        reward_components=arrays["reward_components"][index],
        terminated=arrays["terminated"][index],
        truncated=arrays["truncated"][index],
    )


def _load_phase0(
    config: V10EnvConfig,
) -> tuple[
    RobustRecurrentSACLearner,
    StratifiedBalancedEpisodeReplay,
    dict[str, Any],
    dict[str, np.ndarray],
]:
    standard, _unused, phase0, arrays = balanced_sac._load_phase0(config)
    rng_state = torch.get_rng_state()
    learner = RobustRecurrentSACLearner(
        standard.observation_dim,
        standard.action_dim,
        expected_strata=STRATA,
        seed=pilot.TRAIN_SEED,
        macro_gamma=config.reward_discount_gamma ** decision_repeat_steps(config),
    )
    learner.actor.load_state_dict(standard.actor.state_dict())
    learner.critics.load_state_dict(standard.critics.state_dict())
    learner.target_critics.load_state_dict(standard.target_critics.state_dict())
    learner.update_count = int(standard.update_count)
    with torch.no_grad():
        learner.log_alpha.fill_(math.log(INITIAL_ALPHA))
    torch.set_rng_state(rng_state)
    replay = _new_replay(learner, config, episode_count=72)
    for index in range(72):
        _add_episode(replay, arrays, index, prefix="phase0")
    return learner, replay, phase0, arrays


def _update_phase(
    learner: RobustRecurrentSACLearner,
    replay: StratifiedBalancedEpisodeReplay,
    *,
    reward_mean: float,
    reward_std: float,
) -> dict[str, Any]:
    results = []
    worst_actor_counts = {name: 0 for name in STRATA}
    worst_critic_counts = {name: 0 for name in STRATA}
    for _ in range(UPDATES_PER_PHASE):
        raw = replay.sample(BATCH_SIZE)
        batch = replace(raw, rewards=(raw.rewards - reward_mean) / reward_std)
        result = learner.update(batch)
        if not result.all_finite:
            raise RuntimeError("robust recurrent SAC update became non-finite")
        results.append(result)
        worst_actor_counts[learner.last_robust_summary["worst_actor_stratum"]] += 1
        worst_critic_counts[learner.last_robust_summary["worst_critic_stratum"]] += 1
    sampling = replay.sampling_audit()
    return {
        "update_count": UPDATES_PER_PHASE,
        "episode_count": replay.episode_count,
        "all_updates_finite": all(result.all_finite for result in results),
        "last_100_mean_critic_loss": float(
            np.mean([result.critic_loss for result in results[-100:]])
        ),
        "last_100_mean_actor_loss": float(
            np.mean([result.actor_loss for result in results[-100:]])
        ),
        "alpha_final": results[-1].alpha,
        "worst_actor_stratum_counts": worst_actor_counts,
        "worst_critic_stratum_counts": worst_critic_counts,
        "sampling": sampling,
    }


def _collect_epoch_one(
    learner: RobustRecurrentSACLearner,
    config: V10EnvConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scenarios = pilot._training_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    actor_before = pilot._parameter_snapshot(learner.actor)
    critics_before = pilot._parameter_snapshot(learner.critics)
    targets_before = pilot._parameter_snapshot(learner.target_critics)
    alpha_before = learner.log_alpha.detach().clone()
    rows = []
    episodes = []
    try:
        two_epoch._advance_to_epoch_one(env, len(scenarios))
        for index in range(len(scenarios)):
            arrays, row = pilot._collect_training_episode(
                env, learner, episode_index=72 + index
            )
            episodes.append(arrays)
            rows.append(row)
    finally:
        env.close()
    payload = {
        name: np.stack([episode[name] for episode in episodes])
        for name in (
            "observations",
            "commanded_actions",
            "executed_actions",
            "rewards",
            "reward_components",
            "terminated",
            "truncated",
        )
    }
    payload.update(
        {
            "abilities": np.asarray([row["ability"] for row in rows]),
            "response_branches": np.asarray(
                [row["response_branch"] for row in rows]
            ),
            "task_group_ids": np.asarray(
                [row["scenario_group_id"] for row in rows], dtype=np.int64
            ),
            "scenario_ids": np.asarray(
                [row["scenario_id"] for row in rows], dtype=np.int64
            ),
            "schedule_epochs": np.asarray(
                [row["schedule_epoch"] for row in rows], dtype=np.int64
            ),
            "episode_seeds": np.asarray(
                [row["episode_seed"] for row in rows], dtype=np.int64
            ),
            "gaze_source_sequence_indices": np.asarray(
                [row["gaze_source_sequence_index"] for row in rows],
                dtype=np.int64,
            ),
            "gaze_source_start_indices": np.asarray(
                [row["gaze_source_start_index"] for row in rows], dtype=np.int64
            ),
        }
    )
    np.savez_compressed(EPOCH1_DATASET, **payload)
    phase0 = json.loads(PHASE0_REPORT.read_text(encoding="utf-8"))
    phase0_roots = {
        int(row["scenario_id"]): int(row["episode_seed"])
        for row in phase0["episodes"]
    }
    pairing = pilot._training_group_audit(rows)
    integrity = {
        "episode_count": len(rows),
        "all_schedule_epoch_one": all(row["schedule_epoch"] == 1 for row in rows),
        "episode_roots_changed_from_phase0": all(
            int(row["episode_seed"]) != phase0_roots[int(row["scenario_id"])]
            for row in rows
        ),
        "all_complete": all(
            row["decision_count"] == 50
            and row["physical_step_count"] == config.max_steps
            and row["completed_by_time_limit"]
            for row in rows
        ),
        "all_finite": all(row["finite"] and not row["numerical_failure"] for row in rows),
        "zero_robot_force_limits": all(row["robot_force_limit_count"] == 0 for row in rows),
        "all_nine_case_groups_exact": bool(pairing["all_nine_case_groups_exact"]),
        "zero_updates_during_collection": (
            all(
                torch.equal(old, new)
                for old, new in zip(
                    actor_before, learner.actor.parameters(), strict=True
                )
            )
            and all(
                torch.equal(old, new)
                for old, new in zip(
                    critics_before, learner.critics.parameters(), strict=True
                )
            )
            and all(
                torch.equal(old, new)
                for old, new in zip(
                    targets_before, learner.target_critics.parameters(), strict=True
                )
            )
            and torch.equal(alpha_before, learner.log_alpha.detach())
        ),
        "pairing": pairing,
        "rows": rows,
    }
    return payload, integrity


def _event_two_second_rows(
    rows: list[dict[str, Any]],
    traces: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    indexed = {
        (int(row["scenario_group_id"]), float(row["ability"]), row["response_branch"]): row
        for row in rows
    }
    output = []
    for group in sorted({int(row["scenario_group_id"]) for row in rows}):
        for ability in ABILITIES:
            responsive = indexed[(group, ability, "challenge_responsive")]
            persistent = indexed[(group, ability, "persistent_low")]
            response_time = responsive["candidate_response_time_seconds"]
            value = None
            if response_time is not None:
                times = traces["decision_time_s"][responsive["episode_index"]]
                mask = (times >= float(response_time)) & (
                    times < float(response_time) + 2.0
                )
                responsive_actions = traces["decision_commanded_residual"][
                    responsive["episode_index"]
                ][mask]
                persistent_actions = traces["decision_commanded_residual"][
                    persistent["episode_index"]
                ][mask]
                value = float(np.mean(persistent_actions - responsive_actions))
            output.append(
                {
                    "scenario_group_id": group,
                    "ability": ability,
                    "responsive_recovered": response_time is not None,
                    "persistent_recovered": persistent["candidate_response_time_seconds"] is not None,
                    "persistent_minus_responsive_mean_residual_first_2s": value,
                }
            )
    return output


def _patient_summary(
    rows: list[dict[str, Any]],
    reference: dict[str, Any],
) -> dict[str, Any]:
    references = {int(row["scenario_id"]): row for row in reference["reference_rows"]}
    scenario_rows = []
    for row in rows:
        ref = references[int(row["scenario_id"])]
        metrics = ref["selected_metrics"]
        scenario_rows.append(
            {
                **row,
                "reference_controller": ref["selected_controller"],
                "reference_episode_return": float(metrics["episode_return"]),
                "reference_mean_tracking_error_m": float(
                    metrics["physical_mean_tracking_error_m"]
                ),
                "reference_time_above_20mm_seconds": float(
                    metrics["time_above_20mm_seconds"]
                ),
                "reference_time_above_50mm_seconds": float(
                    metrics["time_above_50mm_seconds"]
                ),
                "reference_robot_force_impulse_n_s": float(
                    metrics["robot_force_impulse_n_s"]
                ),
            }
        )
    patient_rows = []
    for ability in ABILITIES:
        for branch in BRANCHES:
            selected = [
                row
                for row in scenario_rows
                if np.isclose(row["ability"], ability)
                and row["response_branch"] == branch
            ]
            patient_rows.append(
                {
                    "patient_type": _stratum(ability, branch),
                    "scenario_count": len(selected),
                    "mean_return": float(np.mean([row["episode_return"] for row in selected])),
                    "mean_return_minus_reference": float(
                        np.mean(
                            [
                                row["episode_return"] - row["reference_episode_return"]
                                for row in selected
                            ]
                        )
                    ),
                    "mean_tracking_error_m": float(
                        np.mean([row["mean_tracking_error_m"] for row in selected])
                    ),
                    "reference_mean_tracking_error_m": float(
                        np.mean([row["reference_mean_tracking_error_m"] for row in selected])
                    ),
                    "time_above_20mm_seconds": float(
                        np.mean([row["time_above_20mm_seconds"] for row in selected])
                    ),
                    "reference_time_above_20mm_seconds": float(
                        np.mean([row["reference_time_above_20mm_seconds"] for row in selected])
                    ),
                    "time_above_50mm_seconds": float(
                        np.mean([row["time_above_50mm_seconds"] for row in selected])
                    ),
                    "reference_time_above_50mm_seconds": float(
                        np.mean([row["reference_time_above_50mm_seconds"] for row in selected])
                    ),
                    "robot_force_impulse_n_s": float(
                        np.mean([row["robot_force_impulse_n_s"] for row in selected])
                    ),
                    "reference_robot_force_impulse_n_s": float(
                        np.mean([row["reference_robot_force_impulse_n_s"] for row in selected])
                    ),
                }
            )
    return {"scenario_rows": scenario_rows, "patient_type_rows": patient_rows}


def run(config_path: Path = CONFIG) -> dict[str, Any]:
    for path in (EPOCH1_DATASET, TRACE_DATASET, REPORT, MODEL):
        if path.exists():
            raise FileExistsError(f"robust pilot artifact already exists: {path}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    learner, phase0_replay, phase0, phase0_arrays = _load_phase0(config)
    actor_before = pilot._parameter_snapshot(learner.actor)
    critics_before = pilot._parameter_snapshot(learner.critics)
    targets_before = pilot._parameter_snapshot(learner.target_critics)
    reward_mean = float(phase0["frozen_raw_reward_mean"])
    reward_std = float(phase0["frozen_raw_reward_std"])

    first_phase = _update_phase(
        learner,
        phase0_replay,
        reward_mean=reward_mean,
        reward_std=reward_std,
    )
    epoch1_arrays, collection = _collect_epoch_one(learner, config)
    collection_required = (
        "all_schedule_epoch_one",
        "episode_roots_changed_from_phase0",
        "all_complete",
        "all_finite",
        "zero_robot_force_limits",
        "all_nine_case_groups_exact",
        "zero_updates_during_collection",
    )
    if not all(bool(collection[name]) for name in collection_required):
        raise RuntimeError("policy-dependent coverage collection failed integrity")

    combined = _new_replay(learner, config, episode_count=144)
    for index in range(72):
        _add_episode(combined, phase0_arrays, index, prefix="phase0")
        _add_episode(combined, epoch1_arrays, index, prefix="epoch1")
    second_phase = _update_phase(
        learner,
        combined,
        reward_mean=reward_mean,
        reward_std=reward_std,
    )

    scenarios = pilot._training_scenarios()
    episode_rows, traces = event_trace._episode_trace(
        config, learner, scenarios=scenarios
    )
    np.savez_compressed(TRACE_DATASET, **traces)
    pair_rows = event_trace._pair_summaries(episode_rows, traces)
    event_two_second = _event_two_second_rows(episode_rows, traces)
    policy_rows, branch_integrity = policy_history._collect_policy_history_rows(
        learner, config
    )
    critic_summary = policy_history._summarize(policy_rows)
    reference = json.loads(TRACKING_REFERENCE.read_text(encoding="utf-8"))
    patient_summary = _patient_summary(episode_rows, reference)

    persistent_rows = [
        row
        for row in patient_summary["patient_type_rows"]
        if row["patient_type"].endswith("__persistent_low")
    ]
    recovered_event_rows = [
        row for row in event_two_second if row["responsive_recovered"]
    ]
    integrity_gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
            and ACTION_CONTRACT_VERSION == "0.4-range-calibrated"
        ),
        "exact_update_budget": learner.update_count == 2 * UPDATES_PER_PHASE,
        "phase0_stratum_balanced": first_phase["sampling"]["stratum_draw_count_span"] == 0,
        "combined_stratum_balanced": second_phase["sampling"]["stratum_draw_count_span"] == 0,
        "coverage_collection_integrity": all(
            bool(collection[name]) for name in collection_required
        ),
        "all_updates_finite_and_networks_changed": (
            first_phase["all_updates_finite"]
            and second_phase["all_updates_finite"]
            and pilot._maximum_parameter_change(actor_before, learner.actor) > 0.0
            and pilot._maximum_parameter_change(critics_before, learner.critics) > 0.0
            and pilot._maximum_parameter_change(targets_before, learner.target_critics) > 0.0
        ),
        "all_72_policy_episodes_complete_finite": (
            len(episode_rows) == 72
            and all(
                row["completed_by_time_limit"] and row["all_finite"]
                for row in episode_rows
            )
        ),
        "zero_robot_force_limits": (
            all(row["robot_force_limit_count"] == 0 for row in episode_rows)
            and branch_integrity["robot_force_limit_count"] == 0
        ),
        "policy_history_branches_complete_finite": (
            branch_integrity["branch_count"] == 144
            and branch_integrity["complete_branch_count"] == 144
            and branch_integrity["finite_branch_count"] == 144
            and branch_integrity["numerical_failure_count"] == 0
        ),
        "paired_pre_response_identity": all(
            row["pre_response_max_observation_difference"] == 0.0
            and row["pre_response_max_action_difference"] == 0.0
            for row in pair_rows
        ),
    }
    learning_gates = {
        "critic_mean_ordering_positive": critic_summary["mean_rank_correlation"] > 0.0,
        "critic_selection_beats_shared": critic_summary["critic_selected_mean_gain_over_shared"] > 0.0,
        "actor_selection_beats_shared": critic_summary["actor_continuous_mean_gain_over_shared"] > 0.0,
        "actor_not_collapsed": critic_summary["actor_residual_span"] > 0.10,
        "persistent_tracking_not_worse_than_reference": all(
            row["time_above_50mm_seconds"]
            <= row["reference_time_above_50mm_seconds"] + 1e-9
            and row["time_above_20mm_seconds"]
            <= row["reference_time_above_20mm_seconds"] + 1e-9
            for row in persistent_rows
        ),
        "responsive_recovery_observed": len(recovered_event_rows) > 0,
        "persistent_restores_more_after_response": (
            len(recovered_event_rows) > 0
            and all(
                row["persistent_minus_responsive_mean_residual_first_2s"] > 0.0
                for row in recovered_event_rows
            )
        ),
    }
    all_gates = {**integrity_gates, **learning_gates}
    passed = all(all_gates.values())
    if passed:
        torch.save(
            {
                "learner": learner.state_dict(),
                "strata": STRATA,
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "action_contract": ACTION_CONTRACT_VERSION,
            },
            MODEL,
        )

    source_paths = (
        config_path,
        CONTRACT,
        PHASE0_REPORT,
        PHASE0_DATASET,
        PHASE0_STATE,
        TRACKING_REFERENCE,
        ROOT / "src" / "v10_candidates" / "robust_recurrent_sac.py",
        Path(__file__),
    )
    output = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": time.perf_counter() - started,
        "scope": "training-split robust balanced recurrent SAC pilot",
        "contract": str(CONTRACT.resolve()),
        "heldout_inputs_used": False,
        "initial_alpha": INITIAL_ALPHA,
        "strata": STRATA,
        "training": {
            "phase0_update": first_phase,
            "epoch1_collection": collection,
            "combined_update": second_phase,
            "joint_update_count": learner.update_count,
            "alpha_final": float(learner.alpha.detach().cpu().item()),
        },
        "policy_episode_rows": episode_rows,
        "patient_summary": patient_summary,
        "event_pair_rows": pair_rows,
        "event_two_second_rows": event_two_second,
        "critic_summary": critic_summary,
        "critic_rows": policy_rows,
        "critic_branch_integrity": branch_integrity,
        "integrity_gates": integrity_gates,
        "learning_gates": learning_gates,
        "all_gates_passed": passed,
        "failed_gates": [name for name, value in all_gates.items() if not value],
        "model_retained": MODEL.exists(),
        "training_authorized_after_pilot": False,
        "artifact_hashes": {
            str(EPOCH1_DATASET.resolve()): _sha256(EPOCH1_DATASET),
            str(TRACE_DATASET.resolve()): _sha256(TRACE_DATASET),
        },
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in source_paths
        },
    }
    REPORT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> int:
    result = run(CONFIG)
    print(
        json.dumps(
            {
                "all_gates_passed": result["all_gates_passed"],
                "failed_gates": result["failed_gates"],
                "critic_summary": result["critic_summary"],
                "model_retained": result["model_retained"],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if result["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
