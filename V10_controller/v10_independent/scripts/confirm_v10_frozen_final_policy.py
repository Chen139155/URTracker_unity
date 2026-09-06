from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_final_balanced_72_level_rehabilitation as final  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_FROZEN_FINAL_POLICY_CONFIRMATION_CONTRACT.md"
SOURCE_OUTPUT = ROOT / "reports" / "E2_V10_FINAL_BALANCED_72_LEVEL_REHABILITATION"
SOURCE_CHECKPOINT = SOURCE_OUTPUT / "final_policy.checkpoint.pt"
SOURCE_REPORT = SOURCE_OUTPUT / "report.json"
OUTPUT = ROOT / "reports" / "E3B_V10_FROZEN_FINAL_POLICY_CONFIRMATION"
REPORT = OUTPUT / "report.json"
MANIFEST = OUTPUT / "manifest.json"
INVENTORY = OUTPUT / "inventory.json"

EXPECTED_CHECKPOINT_SHA256 = (
    "8288367199C1070D787CA90DD5BCCECF66F1C3DFBC5C4A3766EF6AAE591F5376"
)
EXPECTED_SOURCE_STATUS = "stopped_final_test_scientific_failure"
EXPECTED_UPDATE_COUNT = 27_648
CONFIRMATION_SEED = 2026081211
ORDER_SEED = 2026081212
LONG_SEED = 2026081213
CONFIRMATION_STABLE_SOURCES = frozenset({36, 40, 42, 45, 46, 47, 53, 58})
CONFIRMATION_LAPSE_SOURCES = frozenset({51, 61})
CONFIRMATION_SOURCES = CONFIRMATION_STABLE_SOURCES | CONFIRMATION_LAPSE_SOURCES
LONG_STABLE_SOURCES = frozenset({54, 57})
LONG_LAPSE_SOURCES = frozenset({51, 61})
LONG_SOURCES = LONG_STABLE_SOURCES | LONG_LAPSE_SOURCES
SOURCE_TRAIN = frozenset(range(36))
SOURCE_VALIDATION = frozenset({44, 49})
SOURCE_TEST = frozenset({60})
CONTROLLERS = ("policy", "fixed_k30", "rule_aan")


@dataclass(frozen=True)
class ConfirmationContext:
    name: str
    phase_rad: float
    period_seconds: float
    stable_gaze_sources: frozenset[int]
    lapse_gaze_sources: frozenset[int]


@dataclass(frozen=True)
class ConfirmationCase:
    case_index: int
    context: ConfirmationContext
    scenario: final.ActionConditionedScenario


CONTEXTS = (
    ConfirmationContext(
        "C1", math.pi / 8.0, 8.50, frozenset({36, 40}), frozenset({51})
    ),
    ConfirmationContext(
        "C2", 5.0 * math.pi / 8.0, 9.00, frozenset({42, 45}), frozenset({51})
    ),
    ConfirmationContext(
        "C3", 9.0 * math.pi / 8.0, 10.25, frozenset({46, 47}), frozenset({61})
    ),
    ConfirmationContext(
        "C4", 13.0 * math.pi / 8.0, 10.75, frozenset({53, 58}), frozenset({61})
    ),
)


def _case_gaze_sources(case: ConfirmationCase) -> frozenset[int]:
    return (
        case.context.stable_gaze_sources
        if case.scenario.response_branch == "stable"
        else case.context.lapse_gaze_sources
    )


def _long_gaze_sources(scenario: final.ActionConditionedScenario) -> frozenset[int]:
    return (
        LONG_STABLE_SOURCES
        if scenario.response_branch == "stable"
        else LONG_LAPSE_SOURCES
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=final._json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _seed(*values: int) -> int:
    return int(np.random.SeedSequence(values).generate_state(1, dtype=np.uint32)[0])


def confirmation_cases() -> tuple[ConfirmationCase, ...]:
    cases: list[ConfirmationCase] = []
    for context_index, context in enumerate(CONTEXTS):
        scenarios = final.action_conditioned_training_scenarios(
            abilities=final.ABILITIES,
            response_branches=final.BRANCHES,
            phases_rad=(context.phase_rad,),
            periods_seconds=(context.period_seconds,),
            initial_tracking_error_m=final.previous.INITIAL_ERROR_M,
            initial_endpoint_at_trajectory_center=True,
            seed_namespace=_seed(CONFIRMATION_SEED, context_index),
        )
        for scenario in scenarios:
            cases.append(ConfirmationCase(len(cases), context, scenario))
    return tuple(cases)


def ordered_confirmation_jobs() -> tuple[tuple[int, str], ...]:
    jobs = [
        (case.case_index, controller)
        for case in confirmation_cases()
        for controller in CONTROLLERS
    ]
    rng = np.random.default_rng(ORDER_SEED)
    return tuple(jobs[int(index)] for index in rng.permutation(len(jobs)))


def long_scenarios() -> tuple[final.ActionConditionedScenario, ...]:
    base = final.action_conditioned_training_scenarios(
        abilities=final.ABILITIES,
        response_branches=final.BRANCHES,
        phases_rad=(0.0,),
        periods_seconds=(final.TEST_PERIOD,),
        initial_tracking_error_m=final.previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=LONG_SEED,
    )
    return tuple(
        replace(
            scenario,
            initial_phase_rad=math.pi / 16.0 + 2.0 * math.pi * index / 9.0,
        )
        for index, scenario in enumerate(base)
    )


def preflight() -> dict[str, Any]:
    cases = confirmation_cases()
    patients = Counter(
        final.patient_key(case.scenario.ability, case.scenario.response_branch)
        for case in cases
    )
    jobs = ordered_confirmation_jobs()
    source_report = (
        json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
        if SOURCE_REPORT.exists() else {}
    )
    source_checkpoint_hash = _sha256(SOURCE_CHECKPOINT) if SOURCE_CHECKPOINT.exists() else None
    gates = {
        "source_checkpoint_exists": SOURCE_CHECKPOINT.is_file(),
        "source_checkpoint_hash_exact": source_checkpoint_hash == EXPECTED_CHECKPOINT_SHA256,
        "source_report_status_exact": source_report.get("status") == EXPECTED_SOURCE_STATUS,
        "exact_nine_patients_four_contexts": len(cases) == 36
        and len(patients) == 9 and set(patients.values()) == {4},
        "exact_one_hundred_eight_jobs": len(jobs) == 108 and len(set(jobs)) == 108,
        "every_case_has_three_controllers": all(
            Counter(controller for index, controller in jobs if index == case.case_index)
            == Counter(CONTROLLERS)
            for case in cases
        ),
        "confirmation_sources_exact": frozenset().union(*(
            context.stable_gaze_sources | context.lapse_gaze_sources
            for context in CONTEXTS
        )) == CONFIRMATION_SOURCES,
        "source_partitions_disjoint_from_model_data": CONFIRMATION_SOURCES.isdisjoint(
            SOURCE_TRAIN | SOURCE_VALIDATION | SOURCE_TEST
        ) and LONG_SOURCES.isdisjoint(SOURCE_TRAIN | SOURCE_VALIDATION | SOURCE_TEST),
        "exact_nine_long_scenarios": len(long_scenarios()) == 9,
    }
    return {
        "gates": gates,
        "all_passed": all(gates.values()),
        "source_checkpoint_sha256": source_checkpoint_hash,
        "patient_counts": dict(sorted(patients.items())),
        "contexts": [
            {
                "name": context.name,
                "phase_rad": context.phase_rad,
                "period_seconds": context.period_seconds,
                "stable_gaze_sources": sorted(context.stable_gaze_sources),
                "lapse_gaze_sources": sorted(context.lapse_gaze_sources),
            }
            for context in CONTEXTS
        ],
        "job_order": [
            {"case_index": index, "controller": controller}
            for index, controller in jobs
        ],
    }


def _load_frozen_learner(config: Any) -> final.ContinuousTaskFirstSAC:
    probe_case = confirmation_cases()[0]
    probe = final._single_scenario_env(
        config,
        probe_case.scenario,
        scheduler_seed=_seed(CONFIRMATION_SEED, probe_case.case_index),
        allowed_gaze_trials=_case_gaze_sources(probe_case),
        record=False,
    )
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    learner = final._new_learner(config, observation_dim)
    payload = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    final._load_learner_state(learner, payload["learner"])
    if learner.update_count != EXPECTED_UPDATE_COUNT:
        raise RuntimeError("source checkpoint update count mismatch")
    return learner


def _plan_confirmation_provenance(config: Any) -> list[dict[str, Any]]:
    plan = []
    for case in confirmation_cases():
        env_seed = _seed(CONFIRMATION_SEED, case.case_index)
        env = final._single_scenario_env(
            config,
            case.scenario,
            scheduler_seed=env_seed,
            allowed_gaze_trials=_case_gaze_sources(case),
            record=False,
        )
        try:
            _, info = env.reset(seed=env_seed)
        finally:
            env.close()
        plan.append(
            {
                "cell_key": final.patient_key(
                    case.scenario.ability, case.scenario.response_branch
                ),
                "initial_phase_rad": case.scenario.initial_phase_rad,
                "episode_seed": int(info["training_episode_seed"]),
                "gaze_source_sequence_index": int(
                    info["training_gaze_source_sequence_index"]
                ),
                "gaze_source_start_index": int(
                    info["training_gaze_source_start_index"]
                ),
            }
        )
    return plan


def _plan_long_provenance(config: Any) -> list[dict[str, Any]]:
    long_config = replace(config, episode_seconds=300.0)
    plan = []
    for index, scenario in enumerate(long_scenarios()):
        env_seed = _seed(LONG_SEED, index)
        env = final._single_scenario_env(
            long_config,
            scenario,
            scheduler_seed=env_seed,
            allowed_gaze_trials=_long_gaze_sources(scenario),
            record=False,
        )
        try:
            _, info = env.reset(seed=env_seed)
        finally:
            env.close()
        plan.append(
            {
                "cell_key": final.patient_key(
                    scenario.ability, scenario.response_branch
                ),
                "initial_phase_rad": scenario.initial_phase_rad,
                "episode_seed": int(info["training_episode_seed"]),
                "gaze_source_sequence_index": int(
                    info["training_gaze_source_sequence_index"]
                ),
                "gaze_source_start_index": int(
                    info["training_gaze_source_start_index"]
                ),
            }
        )
    return plan


def _tensor_state_copy(learner: final.ContinuousTaskFirstSAC) -> dict[str, Any]:
    return copy.deepcopy(learner.state_dict())


def _deep_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return bool(torch.equal(left.detach().cpu(), right.detach().cpu()))
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return bool(np.array_equal(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _deep_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _deep_equal(a, b) for a, b in zip(left, right)
        )
    return bool(left == right)


def _long_decision_budget_complete(episodes: Sequence[dict[str, Any]]) -> bool:
    return len(episodes) == 9 and all(
        int(row["decision_count"]) == 600 for row in episodes
    )


def _run_reference_episode(
    *, config: Any, case: ConfirmationCase, controller: str,
    recorder: Any, env_seed: int,
) -> dict[str, Any]:
    env = final._single_scenario_env(
        config,
        case.scenario,
        scheduler_seed=env_seed,
        allowed_gaze_trials=_case_gaze_sources(case),
        record=True,
    )
    contract = final.ActionContract(config.action_profile)
    fixed = float(contract.residual_to_normalized([0.0])[0])
    rule = final.RuleAANController(contract) if controller == "rule_aan" else None
    try:
        observation, reset_info = env.reset(seed=env_seed)
        initial_info = dict(reset_info)
        info_for_controller = dict(reset_info)
        if rule is not None:
            rule.reset()
        supervisor = final.MeasuredTaskModeSupervisor(final.TOLERANCE_M)
        previous_residual = 0.0
        trace = []
        terminated = truncated = False
        for decision_index in range(final.decisions_per_episode(config)):
            start_observation = np.asarray(observation, dtype=np.float64).copy()
            mode = supervisor.mode
            if rule is None:
                requested = fixed
                selection = "fixed_k30"
            else:
                requested = float(
                    np.asarray(rule.predict(observation, info_for_controller)).reshape(-1)[0]
                )
                selection = "existing_rule_aan_continuous"
            next_observation, _, terminated, truncated, info = env.step(
                np.asarray([requested], dtype=np.float32)
            )
            block_median = float(np.median(info["macro_tracking_errors_m"]))
            next_mode = supervisor.observe_completed_block(block_median).current_mode
            executed = float(np.asarray(info["policy_action"])[0])
            reward, components = final.qualified_block_therapeutic_reward(
                block_median_error_m=block_median,
                patient_support_impulse_n_s=float(
                    info["macro_patient_active_task_support_impulse_n_s"]
                ),
                robot_support_impulse_n_s=float(info["macro_robot_task_support_impulse_n_s"]),
                executed_residual=executed,
                previous_executed_residual=previous_residual,
            )
            row = final.mechanism._continuous_trace_row(
                config=config,
                decision_index=decision_index,
                start_observation=start_observation,
                next_observation=next_observation,
                requested_normalized=requested,
                therapeutic_reward=reward,
                reward_components=components,
                info=info,
                mode=mode,
                next_mode=next_mode,
                selection_mode=selection,
                policy_decision=None,
            )
            cell = final.patient_key(case.scenario.ability, case.scenario.response_branch)
            trace.append(
                recorder.append_decision(
                    row,
                    split=f"confirmation_{controller}",
                    episode_index=case.case_index,
                    cell_key=cell,
                )
            )
            observation = next_observation
            info_for_controller = info
            previous_residual = executed
            if terminated or truncated:
                break
        episode = final.mechanism._episode_summary(
            episode_index=case.case_index,
            reset_info=initial_info,
            trace=trace,
            terminated=terminated,
            truncated=truncated,
        )
        recorder.episodes.append(
            {
                "split": f"confirmation_{controller}",
                "context": case.context.name,
                **final.mechanism._compact_episode(episode),
            }
        )
        return episode
    finally:
        env.close()


def _run_confirmation(
    config: Any,
    learner: final.ContinuousTaskFirstSAC,
    registered_provenance: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    cases = confirmation_cases()
    roots = {
        controller: OUTPUT / "confirmation_shards" / controller
        for controller in CONTROLLERS
    }
    for root in roots.values():
        final._configure_recorder_paths(root)
    recorders = {
        controller: final.mechanism.RunRecorder(root=root)
        for controller, root in roots.items()
    }
    episodes: dict[str, list[dict[str, Any] | None]] = {
        controller: [None] * len(cases) for controller in CONTROLLERS
    }
    try:
        for case_index, controller in ordered_confirmation_jobs():
            case = cases[case_index]
            env_seed = _seed(CONFIRMATION_SEED, case_index)
            if controller == "policy":
                env = final._single_scenario_env(
                    config,
                    case.scenario,
                    scheduler_seed=env_seed,
                    allowed_gaze_trials=_case_gaze_sources(case),
                    record=True,
                )
                try:
                    episode = final.mechanism._run_episode(
                        env=env,
                        config=config,
                        learner=learner,
                        replay=None,
                        recorder=recorders[controller],
                        episode_index=case_index,
                        split="confirmation_policy",
                        exploration_targets=None,
                        deterministic=True,
                        reset_seed=env_seed,
                    )
                finally:
                    env.close()
            else:
                episode = _run_reference_episode(
                    config=config,
                    case=case,
                    controller=controller,
                    recorder=recorders[controller],
                    env_seed=env_seed,
                )
            episodes[controller][case_index] = episode
    finally:
        for recorder in recorders.values():
            recorder.close()

    typed_episodes = {
        controller: [row for row in rows if row is not None]
        for controller, rows in episodes.items()
    }
    outcomes = {
        controller: final._aggregate_by_patient(rows)
        for controller, rows in typed_episodes.items()
    }
    provenance = {
        controller: final.ability_eval._provenance(rows)
        for controller, rows in typed_episodes.items()
    }
    key = "equal_weight_mean_effective_patient_task_support_n"
    patient_gates = {
        patient: outcomes["policy"]["by_patient"][patient][
            "mean_effective_patient_task_support_n"
        ] >= min(
            outcomes["fixed_k30"]["by_patient"][patient][
                "mean_effective_patient_task_support_n"
            ],
            outcomes["rule_aan"]["by_patient"][patient][
                "mean_effective_patient_task_support_n"
            ],
        )
        for patient in outcomes["policy"]["by_patient"]
    }
    all_rows = [
        row for controller_rows in typed_episodes.values() for row in controller_rows
    ]
    gates = {
        "all_one_hundred_eight_sessions_complete_finite": len(all_rows) == 108 and all(
            row["completed_by_time_limit"] and row["finite"]
            and not row["numerical_failure"] for row in all_rows
        ),
        "all_policy_sessions_recover": all(
            row["recovered"] for row in outcomes["policy"]["episodes"]
        ),
        "controllers_exactly_paired": provenance["policy"]
        == provenance["fixed_k30"] == provenance["rule_aan"],
        "all_sessions_match_registered_provenance": provenance["policy"]
        == list(registered_provenance),
        "policy_patient_contribution_not_lower_than_stronger_reference": outcomes[
            "policy"
        ]["aggregate"][key] >= max(
            outcomes["fixed_k30"]["aggregate"][key],
            outcomes["rule_aan"]["aggregate"][key],
        ),
        "no_patient_combination_below_both_references": all(patient_gates.values()),
        "no_robot_force_limit": all(row["robot_force_limit_count"] == 0 for row in all_rows),
    }
    return {
        "outcomes": outcomes,
        "provenance": provenance["policy"],
        "gates": gates,
        "patient_gates": patient_gates,
        "all_gates_passed": all(gates.values()),
        "shards": [str(path.resolve()) for path in roots.values()],
    }


def _run_long_sessions(
    config: Any,
    learner: final.ContinuousTaskFirstSAC,
    registered_provenance: Sequence[dict[str, Any]],
    confirmation_provenance: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    long_config = replace(config, episode_seconds=300.0)
    episodes = []
    shards = []
    for index, scenario in enumerate(long_scenarios()):
        shard = OUTPUT / "long_session_shards" / f"patient_{index:02d}"
        final._configure_recorder_paths(shard)
        recorder = final.mechanism.RunRecorder(root=shard)
        env_seed = _seed(LONG_SEED, index)
        env = final._single_scenario_env(
            long_config,
            scenario,
            scheduler_seed=env_seed,
            allowed_gaze_trials=_long_gaze_sources(scenario),
            record=True,
        )
        try:
            episode = final.mechanism._run_episode(
                env=env,
                config=long_config,
                learner=learner,
                replay=None,
                recorder=recorder,
                episode_index=index,
                split="confirmation_long_policy",
                exploration_targets=None,
                deterministic=True,
                reset_seed=env_seed,
            )
        finally:
            env.close()
            recorder.close()
        episodes.append(episode)
        shards.append(str(shard.resolve()))
    actual_provenance = final.ability_eval._provenance(episodes)
    confirmation_segments = {
        (
            int(row["gaze_source_sequence_index"]),
            int(row["gaze_source_start_index"]),
        )
        for row in confirmation_provenance
    }
    long_segments = {
        (
            int(row["gaze_source_sequence_index"]),
            int(row["gaze_source_start_index"]),
        )
        for row in actual_provenance
    }
    gates = {
        "nine_long_sessions_complete": _long_decision_budget_complete(episodes),
        "all_long_sessions_finite": all(
            row["finite"] and not row["numerical_failure"] for row in episodes
        ),
        "no_long_session_force_limit": all(
            row["robot_force_limit_count"] == 0 for row in episodes
        ),
        "all_long_sessions_continue_deciding": all(
            int(row["decision_count"]) == 600 for row in episodes
        ),
        "all_long_sessions_match_registered_provenance": actual_provenance
        == list(registered_provenance),
        "long_segments_do_not_reuse_confirmation_starts": long_segments.isdisjoint(
            confirmation_segments
        ),
    }
    return {
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "episodes": [final.mechanism._compact_episode(row) for row in episodes],
        "provenance": actual_provenance,
        "shards": shards,
    }


def _inventory() -> None:
    files = [path for path in OUTPUT.rglob("*") if path.is_file() and path != INVENTORY]
    _write_json(
        INVENTORY,
        {
            "artifacts": [
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
                for path in sorted(files)
            ]
        },
    )


def run() -> dict[str, Any]:
    preflight_result = preflight()
    if not preflight_result["all_passed"]:
        raise RuntimeError("frozen confirmation preflight failed")
    if REPORT.exists():
        raise FileExistsError("confirmation report already exists; refusing to rerun")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__)),
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "source_checkpoint_sha256": _sha256(SOURCE_CHECKPOINT),
        "source_status": EXPECTED_SOURCE_STATUS,
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "preflight": preflight_result,
    }
    _write_json(MANIFEST, manifest)
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = final.k30._temporary_k30_config()
    try:
        learner = _load_frozen_learner(config)
        before_state = _tensor_state_copy(learner)
        before_updates = learner.update_count
        confirmation_plan = _plan_confirmation_provenance(config)
        manifest["confirmation_registered_provenance"] = confirmation_plan
        _write_json(MANIFEST, manifest)
        confirmation = _run_confirmation(config, learner, confirmation_plan)
        after_confirmation_state = _tensor_state_copy(learner)
        confirmation["frozen_state_gates"] = {
            "update_count_unchanged": learner.update_count == before_updates
            == EXPECTED_UPDATE_COUNT,
            "learner_state_unchanged": _deep_equal(before_state, after_confirmation_state),
        }
        confirmation["all_gates_passed"] = confirmation["all_gates_passed"] and all(
            confirmation["frozen_state_gates"].values()
        )
        if not confirmation["all_gates_passed"]:
            status = "stopped_confirmation_scientific_failure"
            long_sessions = None
        else:
            long_plan = _plan_long_provenance(config)
            manifest["long_registered_provenance"] = long_plan
            _write_json(MANIFEST, manifest)
            long_sessions = _run_long_sessions(
                config,
                learner,
                long_plan,
                confirmation_plan,
            )
            after_long_state = _tensor_state_copy(learner)
            long_sessions["frozen_state_gates"] = {
                "update_count_unchanged": learner.update_count == before_updates
                == EXPECTED_UPDATE_COUNT,
                "learner_state_unchanged": _deep_equal(before_state, after_long_state),
            }
            long_sessions["all_gates_passed"] = long_sessions["all_gates_passed"] and all(
                long_sessions["frozen_state_gates"].values()
            )
            status = (
                "independently_confirmed_final_simulation_candidate"
                if long_sessions["all_gates_passed"]
                else "stopped_long_session_failure"
            )
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": status,
            "scope": "frozen final-policy independent confirmation",
            "contract": str(CONTRACT.resolve()),
            "contract_sha256": _sha256(CONTRACT),
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_sha256": _sha256(SOURCE_CHECKPOINT),
            "source_final_test_failure_preserved": True,
            "source_failed_cell_margin_n": -0.00197,
            "preflight": preflight_result,
            "confirmation": confirmation,
            "long_sessions": long_sessions,
            "model_retained_for_real_robot_deployment": False,
            "confirmed_simulation_candidate": status
            == "independently_confirmed_final_simulation_candidate",
            "runtime_seconds": float(time.perf_counter() - started),
        }
        _write_json(REPORT, report)
        manifest.update(
            {
                "status": status,
                "ended_at": datetime.now().astimezone().isoformat(),
                "runtime_seconds": report["runtime_seconds"],
            }
        )
        _write_json(MANIFEST, manifest)
        return report
    except Exception as error:
        manifest.update(
            {
                "status": "mechanical_failure",
                "ended_at": datetime.now().astimezone().isoformat(),
                "failure_type": type(error).__name__,
                "failure_message": str(error),
            }
        )
        _write_json(MANIFEST, manifest)
        raise
    finally:
        if OUTPUT.exists():
            _inventory()


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "status": report["status"],
                "confirmed_simulation_candidate": report[
                    "confirmed_simulation_candidate"
                ],
                "report": str(REPORT.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["confirmed_simulation_candidate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
