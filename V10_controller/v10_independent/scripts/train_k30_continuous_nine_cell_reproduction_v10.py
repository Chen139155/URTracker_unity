"""Run the approved continuous nine-cell AAN mechanism reproduction."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from dataclasses import asdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any, Iterable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_k30_phase_separated_aan_v10 as phase_analysis  # noqa: E402
import train_k30_corrected_closed_loop_learnability_restart_v10 as corrected  # noqa: E402
import train_k30_nine_patient_shared_policy_pilot_v10 as previous  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_k30_therapeutic_return_response_coverage_pilot_v10 as therapeutic  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    action_conditioned_training_scenarios,
)
from v10_candidates.continuous_task_first import (  # noqa: E402
    MeasuredTaskModeSupervisor,
    TaskMode,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousOrderedHistory,
    ContinuousPolicyDecision,
    ContinuousTaskFirstSAC,
    EqualCellContinuousReplay,
    qualified_block_therapeutic_reward,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    TrackingCostActionRepeatWrapper,
)
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.complete_session import (  # noqa: E402
    decision_repeat_steps,
    decisions_per_episode,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_CONTINUOUS_NINE_CELL_REPRODUCTION_CONTRACT.md"
PREFIX = ROOT / "reports" / "E1_K30_CONTINUOUS_NINE_CELL_REPRODUCTION"
REPORT = PREFIX.with_suffix(".json")
CHECKPOINT = PREFIX.with_suffix(".checkpoint.pt")
MANIFEST = PREFIX.with_suffix(".manifest.json")
PHYSICAL_NPZ = PREFIX.with_suffix(".physical_trace.npz")
PHYSICAL_JSONL = PREFIX.with_suffix(".physical_trace.jsonl.gz")
DECISION_NPZ = PREFIX.with_suffix(".decision_trace.npz")
DECISION_JSONL = PREFIX.with_suffix(".decision_trace.jsonl.gz")
EVENTS_CSV = PREFIX.with_suffix(".events.csv")
EPISODES_CSV = PREFIX.with_suffix(".episodes.csv")
TRAINING_CSV = PREFIX.with_suffix(".training.csv")
INVENTORY = PREFIX.with_suffix(".inventory.json")
OLD_REPORT = ROOT / "reports" / "E1_K30_CORRECTED_CLOSED_LOOP_LEARNABILITY_RESTART.json"

TRAIN_SEED = 2026081011
TRAIN_SCHEDULER_SEED = 2026081012
TRAIN_SCENARIO_SEED = 2026081013
EXPLORATION_SEED = 2026081014
VALIDATION_SCHEDULER_SEED = 2026080914
VALIDATION_SCENARIO_SEED = 2026080915
ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = tuple(branch.value for branch in previous.BRANCHES)
PHASES = previous.PHASES
HISTORY_STEPS = 8
TRAIN_EPISODES = 36
WARMUP_EPISODES = 9
UPDATES_PER_EPISODE = 32
EXPECTED_UPDATES = 896
PER_CELL_BATCH = 8
REPLAY_CAPACITY = 2048
TOLERANCE_M = 0.020
DISCRETE_TV_REFERENCE = 11.41111

ARTIFACT_PATHS = (
    REPORT,
    CHECKPOINT,
    MANIFEST,
    PHYSICAL_NPZ,
    PHYSICAL_JSONL,
    DECISION_NPZ,
    DECISION_JSONL,
    EVENTS_CSV,
    EPISODES_CSV,
    TRAINING_CSV,
    INVENTORY,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _cell_key(
    ability: float,
    branch: str,
    response_confirmation_seconds: float | None = None,
) -> str:
    base = f"ability={ability:.2f}|branch={branch}"
    if response_confirmation_seconds is None:
        return base
    return f"{base}|confirmation={float(response_confirmation_seconds):.2f}"


def _declared_cells() -> tuple[str, ...]:
    return tuple(
        _cell_key(ability, branch)
        for branch in BRANCHES
        for ability in ABILITIES
    )


def _training_cycle_scenarios(cycle_index: int):
    all_scenarios = action_conditioned_training_scenarios(
        abilities=ABILITIES,
        response_branches=BRANCHES,
        phases_rad=PHASES,
        periods_seconds=(previous.PERIOD_SECONDS,),
        initial_tracking_error_m=previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        seed_namespace=TRAIN_SCENARIO_SEED,
    )
    cells = _declared_cells()
    selected = []
    for cell_index, cell in enumerate(cells):
        phase = float(PHASES[(cell_index + cycle_index) % len(PHASES)])
        matches = [
            scenario
            for scenario in all_scenarios
            if _cell_key(scenario.ability, scenario.response_branch) == cell
            and np.isclose(scenario.initial_phase_rad, phase)
        ]
        if len(matches) != 1:
            raise RuntimeError("cycle scenario mapping is not unique")
        selected.append(matches[0])
    return tuple(selected)


def _cycle_scheduler_seed(cycle_index: int) -> int:
    return int(
        np.random.SeedSequence(
            [TRAIN_SCHEDULER_SEED, cycle_index]
        ).generate_state(1, dtype=np.uint32)[0]
    )


def _cycle_env(config: Any, cycle_index: int, *, record: bool):
    wrapped = ActionConditionedPatientScenarioEnv(
        config,
        scheduler_seed=_cycle_scheduler_seed(cycle_index),
        scenarios=_training_cycle_scenarios(cycle_index),
        allowed_gaze_trials=set(range(36)),
    )
    repeat_steps = decision_repeat_steps(config)
    return TrackingCostActionRepeatWrapper(
        wrapped,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            config.reward_discount_gamma_per_decision, repeat_steps
        ),
        record_paper_physical_trace=record,
    )


def _exploration_targets(episode_index: int) -> np.ndarray:
    values = np.linspace(-1.0, 1.0, 50, dtype=np.float64)
    rng = np.random.default_rng(
        np.random.SeedSequence([EXPLORATION_SEED, episode_index])
    )
    return values[rng.permutation(len(values))]


def _causal_coverage_target(
    *, event_seen: bool, response_triggered: bool, low_decisions: int
) -> float | None:
    if not event_seen:
        return 1.0
    if not response_triggered and low_decisions < 8:
        return -1.0
    return None


def _compact_episode(episode: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in episode.items() if key != "decision_trace"}


def _csv_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, ensure_ascii=True, default=_json_default)


class RunRecorder:
    """One-pass full JSONL plus compact numeric NPZ and tabular artifacts."""

    def __init__(self, *, root: Path | None = None) -> None:
        if root is None:
            self.physical_jsonl = PHYSICAL_JSONL
            self.decision_jsonl = DECISION_JSONL
            self.physical_npz = PHYSICAL_NPZ
            self.decision_npz = DECISION_NPZ
            self.events_csv = EVENTS_CSV
            self.episodes_csv = EPISODES_CSV
            self.training_csv = TRAINING_CSV
        else:
            self.physical_jsonl = root / "physical.jsonl.gz"
            self.decision_jsonl = root / "decision.jsonl.gz"
            self.physical_npz = root / "physical.npz"
            self.decision_npz = root / "decision.npz"
            self.events_csv = root / "events.csv"
            self.episodes_csv = root / "episodes.csv"
            self.training_csv = root / "training.csv"
        self._physical_stream = gzip.open(self.physical_jsonl, "wt", encoding="utf-8")
        self._decision_stream = gzip.open(self.decision_jsonl, "wt", encoding="utf-8")
        self.physical_core: dict[str, list[Any]] = {
            key: []
            for key in (
                "split",
                "episode_index",
                "cell_key",
                "decision_index",
                "sample_index_in_decision",
                "time_seconds",
                "target_position_xy_m",
                "target_velocity_xy_mps",
                "endpoint_position_xy_m",
                "endpoint_velocity_xy_mps",
                "tracking_error_xy_m",
                "tracking_error_m",
                "interaction_force_xy_n",
                "patient_active_force_xy_n",
                "robot_applied_force_xy_n",
                "patient_active_task_support_n",
                "robot_task_support_n",
                "patient_active_task_power_w",
                "robot_task_power_w",
                "executed_delta_k",
                "applied_k_n_per_m",
                "applied_d_n_s_per_m",
                "applied_m_kg",
                "gaze_relative_error",
                "gaze_attention_level",
                "gaze_engagement_level",
                "gaze_source_sequence_index",
                "robot_force_limited",
                "safety_trigger_reason",
            )
        }
        self.decision_core: dict[str, list[Any]] = {
            key: []
            for key in (
                "split",
                "episode_index",
                "cell_key",
                "decision_index",
                "mode",
                "selection_mode",
                "requested_normalized_target",
                "requested_delta_k",
                "executed_delta_k",
                "block_median_tracking_error_m",
                "block_fraction_above_20mm",
                "block_patient_active_task_support_impulse_n_s",
                "block_robot_task_support_impulse_n_s",
                "therapeutic_reward",
                "actor_normalized_target",
                "recovery_normalized_target",
                "actor_tracking_first",
                "actor_tracking_second",
                "actor_proposal_feasible",
            )
        }
        self.events: list[dict[str, Any]] = []
        self.episodes: list[dict[str, Any]] = []
        self.training: list[dict[str, Any]] = []
        self.physical_count = 0
        self.decision_count = 0
        self.closed = False

    def append_decision(
        self,
        row: dict[str, Any],
        *,
        split: str,
        episode_index: int,
        cell_key: str,
    ) -> dict[str, Any]:
        value = copy.deepcopy(row)
        physical_rows = value.pop("paper_physical_trace", [])
        value.pop("paper_physical_trace_schema", None)
        value["split"] = split
        value["episode_index"] = int(episode_index)
        value["cell_key"] = cell_key
        value["physical_trace_start_row"] = self.physical_count
        for physical in physical_rows:
            physical = dict(physical)
            physical.update(
                {
                    "split": split,
                    "episode_index": int(episode_index),
                    "cell_key": cell_key,
                }
            )
            self._physical_stream.write(
                json.dumps(physical, ensure_ascii=True, default=_json_default) + "\n"
            )
            for key in self.physical_core:
                self.physical_core[key].append(physical.get(key))
            if physical.get("gaze_event_onset"):
                self.events.append(
                    {
                        "split": split,
                        "episode_index": episode_index,
                        "cell_key": cell_key,
                        "decision_index": value["decision_index"],
                        "time_seconds": physical["time_seconds"],
                        "event_type": "gaze_onset",
                        "event_detail": physical.get("gaze_attention_state"),
                    }
                )
            if physical.get("gaze_event_recovery"):
                self.events.append(
                    {
                        "split": split,
                        "episode_index": episode_index,
                        "cell_key": cell_key,
                        "decision_index": value["decision_index"],
                        "time_seconds": physical["time_seconds"],
                        "event_type": "gaze_recovery",
                        "event_detail": physical.get("gaze_attention_state"),
                    }
                )
            self.physical_count += 1
        value["physical_trace_row_count"] = len(physical_rows)
        self._decision_stream.write(
            json.dumps(value, ensure_ascii=True, default=_json_default) + "\n"
        )
        for key in self.decision_core:
            self.decision_core[key].append(value.get(key))
        if value.get("mode_transitioned"):
            self.events.append(
                {
                    "split": split,
                    "episode_index": episode_index,
                    "cell_key": cell_key,
                    "decision_index": value["decision_index"],
                    "time_seconds": value["end_time_seconds"],
                    "event_type": "mode_transition",
                    "event_detail": f"{value['mode']}->{value['next_mode']}",
                }
            )
        if any(value.get("candidate_response_triggered_trace", [])):
            self.events.append(
                {
                    "split": split,
                    "episode_index": episode_index,
                    "cell_key": cell_key,
                    "decision_index": value["decision_index"],
                    "time_seconds": value["end_time_seconds"],
                    "event_type": "patient_response_triggered",
                    "event_detail": value.get("response_branch"),
                }
            )
        self.decision_count += 1
        return value

    @staticmethod
    def _np_array(values: list[Any]) -> np.ndarray:
        if not values:
            return np.asarray([], dtype=np.float64)
        if any(value is None for value in values):
            return np.asarray(
                ["" if value is None else str(value) for value in values], dtype=np.str_
            )
        try:
            return np.asarray(values)
        except ValueError:
            return np.asarray(
                [json.dumps(value, ensure_ascii=True) for value in values], dtype=np.str_
            )

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        fields = sorted({key for row in rows for key in row})
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _csv_value(row.get(key)) for key in fields})

    def close(self) -> None:
        if self.closed:
            return
        self._physical_stream.close()
        self._decision_stream.close()
        np.savez_compressed(
            self.physical_npz,
            schema=np.asarray("1.0-continuous-aan-physical-core"),
            **{key: self._np_array(value) for key, value in self.physical_core.items()},
        )
        np.savez_compressed(
            self.decision_npz,
            schema=np.asarray("1.0-continuous-aan-decision-core"),
            **{key: self._np_array(value) for key, value in self.decision_core.items()},
        )
        self._write_csv(self.events_csv, self.events)
        self._write_csv(self.episodes_csv, self.episodes)
        self._write_csv(self.training_csv, self.training)
        self.closed = True


def _continuous_trace_row(
    *,
    config: Any,
    decision_index: int,
    start_observation: np.ndarray,
    next_observation: np.ndarray,
    requested_normalized: float,
    therapeutic_reward: float,
    reward_components: dict[str, float],
    info: dict[str, Any],
    mode: TaskMode,
    next_mode: TaskMode,
    selection_mode: str,
    policy_decision: ContinuousPolicyDecision | None,
) -> dict[str, Any]:
    contract = ActionContract(config.action_profile)
    requested_residual = float(
        contract.normalized_to_residual([requested_normalized])[0]
    )
    nearest = int(np.argmin(np.abs(base.RESIDUAL_GRID - requested_residual)))
    block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=np.float64)
    block_forces = np.asarray(info["macro_robot_forces_n"], dtype=np.float64)
    row = base._decision_trace_row(
        config=config,
        decision_index=decision_index,
        start_observation=start_observation,
        next_observation=next_observation,
        action_index=nearest,
        macro_reward=therapeutic_reward,
        info=info,
        block_errors=block_errors,
        block_forces=block_forces,
        selection_mode=selection_mode,
    )
    row.update(
        {
            "requested_action_index": None,
            "requested_normalized_target": float(requested_normalized),
            "requested_delta_k": requested_residual,
            "environment_reward_diagnostic": float(info["r_total"]),
            "therapeutic_reward": float(therapeutic_reward),
            "therapeutic_reward_components": reward_components,
            "mode": mode.value,
            "next_mode": next_mode.value,
            "mode_transitioned": mode is not next_mode,
            "response_branch": str(info["training_response_branch"]),
            "applied_residual_trace": [
                float(np.asarray(item["executed_delta_k"]).reshape(-1)[0])
                for item in row.get("paper_physical_trace", [])
            ],
            "applied_k_trace_n_per_m": [
                np.asarray(item["applied_k_n_per_m"], dtype=float).tolist()
                for item in row.get("paper_physical_trace", [])
            ],
            "applied_d_trace_n_s_per_m": [
                np.asarray(item["applied_d_n_s_per_m"], dtype=float).tolist()
                for item in row.get("paper_physical_trace", [])
            ],
            "rate_limited_trace": [
                item.get("safety_trigger_reason") == "action_rate_limited"
                for item in row.get("paper_physical_trace", [])
            ],
            "robot_force_limit_count": int(info["macro_robot_force_limit_count"]),
        }
    )
    if policy_decision is None:
        row.update(
            {
                "actor_normalized_target": None,
                "recovery_normalized_target": None,
                "actor_tracking_first": None,
                "actor_tracking_second": None,
                "recovery_tracking_value": None,
                "actor_proposal_feasible": None,
                "recovery_refined": None,
            }
        )
    else:
        row.update(asdict(policy_decision))
    return row


def _episode_action_metrics(trace: list[dict[str, Any]]) -> dict[str, Any]:
    residuals = np.asarray([row["executed_delta_k"] for row in trace], dtype=float)
    requested = np.asarray([row["requested_delta_k"] for row in trace], dtype=float)
    qualified = np.asarray(
        [row["block_median_tracking_error_m"] <= TOLERANCE_M for row in trace],
        dtype=bool,
    )
    physical = np.asarray(
        [value for row in trace for value in row["applied_residual_trace"]],
        dtype=float,
    )
    physical_rates = np.abs(np.diff(np.r_[0.0, physical])) / 0.02
    full_round_trips = 0
    for index in range(len(trace) - 2):
        triple = requested[index : index + 3]
        if not np.all(qualified[index : index + 3]):
            continue
        if (
            np.isclose(triple[0], -0.8)
            and np.isclose(triple[1], 1.2)
            and np.isclose(triple[2], -0.8)
        ) or (
            np.isclose(triple[0], 1.2)
            and np.isclose(triple[1], -0.8)
            and np.isclose(triple[2], 1.2)
        ):
            full_round_trips += 1
    changes = np.diff(requested)
    nonzero = changes[~np.isclose(changes, 0.0)]
    reversals = int(np.sum(nonzero[1:] * nonzero[:-1] < 0.0))
    branches = Counter(row["selection_mode"] for row in trace)
    modes = Counter(row["mode"] for row in trace)
    return {
        "block_end_applied_residual_total_variation": float(
            np.sum(np.abs(np.diff(residuals)))
        ),
        "raw_requested_residual_total_variation": float(
            np.sum(np.abs(np.diff(requested)))
        ),
        "physical_residual_total_variation": float(
            np.sum(np.abs(np.diff(physical)))
        ),
        "maximum_physical_residual_rate_per_second": float(
            np.max(physical_rates) if len(physical_rates) else 0.0
        ),
        "raw_direction_reversal_count": reversals,
        "raw_boundary_fraction": float(
            np.mean(np.isclose(requested, -0.8) | np.isclose(requested, 1.2))
        ),
        "qualified_full_range_three_block_round_trip_count": full_round_trips,
        "selection_branch_counts": dict(branches),
        "mode_counts": dict(modes),
        "entered_therapy": modes[TaskMode.THERAPY.value] > 0,
        "executed_feasible_actor_proposal": branches[
            "qualified_continuous_actor"
        ]
        > 0,
    }


def _episode_summary(
    *,
    episode_index: int,
    reset_info: dict[str, Any],
    trace: list[dict[str, Any]],
    terminated: bool,
    truncated: bool,
) -> dict[str, Any]:
    errors = [value for row in trace for value in row["tracking_error_trace_m"]]
    forces = [value for row in trace for value in row["robot_force_trace_n"]]
    residuals = [row["executed_delta_k"] for row in trace]
    result = base._episode_summary(
        episode_index=episode_index,
        reset_info=reset_info,
        errors=errors,
        forces=forces,
        residuals=residuals,
        terminated=terminated,
        truncated=truncated,
        force_limit_count=int(
            sum(row["robot_force_limit_count"] for row in trace)
        ),
        decision_trace=trace,
    )
    result["cell_key"] = _cell_key(
        result["ability"],
        result["response_branch"],
        reset_info.get("training_response_confirmation_seconds"),
    )
    if "training_response_confirmation_seconds" in reset_info:
        result["response_confirmation_seconds"] = float(
            reset_info["training_response_confirmation_seconds"]
        )
    result["training_scenario_id"] = int(reset_info["training_scenario_id"])
    result["candidate_response_audit"] = therapeutic._response_episode_audit(result)
    result.update(_episode_action_metrics(trace))
    return result


def _run_episode(
    *,
    env: Any,
    config: Any,
    learner: ContinuousTaskFirstSAC,
    replay: EqualCellContinuousReplay | None,
    recorder: RunRecorder,
    episode_index: int,
    split: str,
    exploration_targets: np.ndarray | None,
    deterministic: bool,
    reset_seed: int | None,
    causal_coverage: bool = False,
) -> dict[str, Any]:
    observation, reset_info = env.reset(seed=reset_seed)
    cell = _cell_key(
        float(reset_info["episode_initial_ability"]),
        str(reset_info["training_response_branch"]),
        reset_info.get("training_response_confirmation_seconds"),
    )
    history = ContinuousOrderedHistory(
        int(env.observation_space.shape[0]), HISTORY_STEPS
    )
    history.append(observation, None)
    supervisor = MeasuredTaskModeSupervisor(TOLERANCE_M)
    contract = ActionContract(config.action_profile)
    current_applied_residual = 0.0
    previous_executed_residual = 0.0
    trace: list[dict[str, Any]] = []
    terminated = False
    truncated = False
    causal_event_seen = bool(reset_info.get("candidate_response_eligible", False))
    causal_response_triggered = bool(
        reset_info.get("candidate_response_triggered", False)
    )
    causal_low_decisions = 0
    for decision_index in range(decisions_per_episode(config)):
        state = history.snapshot()
        start_observation = np.asarray(observation, dtype=np.float64).copy()
        mode = supervisor.mode
        policy_decision: ContinuousPolicyDecision | None = None
        causal_action = (
            _causal_coverage_target(
                event_seen=causal_event_seen,
                response_triggered=causal_response_triggered,
                low_decisions=causal_low_decisions,
            )
            if causal_coverage
            else None
        )
        if causal_action is not None:
            requested_normalized = causal_action
            selection_mode = "causal_coverage_exploration"
        elif exploration_targets is not None:
            requested_normalized = float(exploration_targets[decision_index])
            selection_mode = "balanced_continuous_exploration"
        else:
            policy_decision = learner.decide(
                *state,
                mode=mode,
                current_applied_residual=current_applied_residual,
                deterministic=deterministic,
            )
            requested_normalized = policy_decision.selected_normalized_target
            selection_mode = policy_decision.selection_branch
        next_observation, _, terminated, truncated, info = env.step(
            np.asarray([requested_normalized], dtype=np.float32)
        )
        if selection_mode == "causal_coverage_exploration" and requested_normalized < 0.0:
            causal_low_decisions += 1
        if np.any(
            np.asarray(
                info.get("macro_candidate_response_eligible", []), dtype=np.bool_
            )
        ):
            causal_event_seen = True
        if np.any(
            np.asarray(
                info.get("macro_candidate_response_triggered", []), dtype=np.bool_
            )
        ):
            causal_response_triggered = True
        block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=float)
        block_median = float(np.median(block_errors))
        transition = supervisor.observe_completed_block(block_median)
        next_mode = transition.current_mode
        executed_residual = float(np.asarray(info["policy_action"])[0])
        next_applied_normalized = float(
            contract.residual_to_normalized([executed_residual])[0]
        )
        therapeutic_reward, reward_components = qualified_block_therapeutic_reward(
            block_median_error_m=block_median,
            patient_support_impulse_n_s=float(
                info["macro_patient_active_task_support_impulse_n_s"]
            ),
            robot_support_impulse_n_s=float(
                info["macro_robot_task_support_impulse_n_s"]
            ),
            executed_residual=executed_residual,
            previous_executed_residual=previous_executed_residual,
        )
        next_history = copy.deepcopy(history)
        next_history.append(next_observation, requested_normalized)
        if replay is not None:
            replay.add(
                observations=state[0],
                previous_actions=state[1],
                valid=state[2],
                action=requested_normalized,
                current_applied_action=float(
                    contract.residual_to_normalized([current_applied_residual])[0]
                ),
                next_observations=next_history.observations,
                next_previous_actions=next_history.previous_actions,
                next_valid=next_history.valid,
                next_applied_action=next_applied_normalized,
                tracking_signed_margin=block_median / TOLERANCE_M - 1.0,
                therapeutic_reward=therapeutic_reward,
                mode=mode,
                next_mode=next_mode,
                terminated=bool(terminated),
                cell_key=cell,
            )
        row = _continuous_trace_row(
            config=config,
            decision_index=decision_index,
            start_observation=start_observation,
            next_observation=next_observation,
            requested_normalized=requested_normalized,
            therapeutic_reward=therapeutic_reward,
            reward_components=reward_components,
            info=info,
            mode=mode,
            next_mode=next_mode,
            selection_mode=selection_mode,
            policy_decision=policy_decision,
        )
        recorded = recorder.append_decision(
            row,
            split=split,
            episode_index=episode_index,
            cell_key=cell,
        )
        trace.append(recorded)
        history = next_history
        observation = next_observation
        current_applied_residual = executed_residual
        previous_executed_residual = executed_residual
        if terminated or truncated:
            break
    episode = _episode_summary(
        episode_index=episode_index,
        reset_info=reset_info,
        trace=trace,
        terminated=terminated,
        truncated=truncated,
    )
    recorder.episodes.append({"split": split, **_compact_episode(episode)})
    return episode


def _train(
    config: Any, recorder: RunRecorder
) -> tuple[ContinuousTaskFirstSAC, dict[str, Any]]:
    probe = _cycle_env(config, 0, record=False)
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    contract = ActionContract(config.action_profile)
    learner = ContinuousTaskFirstSAC(
        observation_dim,
        action_contract=contract,
        seed=TRAIN_SEED,
        gamma=0.95,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
    )
    cells = _declared_cells()
    replay = EqualCellContinuousReplay(
        observation_dim,
        HISTORY_STEPS,
        cells,
        capacity=REPLAY_CAPACITY,
        seed=TRAIN_SEED,
    )
    episodes: list[dict[str, Any]] = []
    sampled_counts = Counter()
    update_rows: list[dict[str, Any]] = []
    first_update_after_episode: int | None = None
    cell_count = len(cells)
    for cycle_index in range(len(PHASES)):
        env = _cycle_env(config, cycle_index, record=True)
        try:
            for local_index in range(cell_count):
                episode_index = cycle_index * cell_count + local_index
                exploration = (
                    _exploration_targets(episode_index)
                    if episode_index < WARMUP_EPISODES
                    else None
                )
                episode = _run_episode(
                    env=env,
                    config=config,
                    learner=learner,
                    replay=replay,
                    recorder=recorder,
                    episode_index=episode_index,
                    split="training",
                    exploration_targets=exploration,
                    deterministic=False,
                    reset_seed=(
                        _cycle_scheduler_seed(cycle_index)
                        if local_index == 0
                        else None
                    ),
                )
                episodes.append(episode)
                if episode_index >= WARMUP_EPISODES - 1:
                    if first_update_after_episode is None:
                        first_update_after_episode = episode_index
                    for _ in range(UPDATES_PER_EPISODE):
                        batch = replay.sample_equal(PER_CELL_BATCH)
                        sampled_counts.update(batch.cell_keys)
                        update = learner.update(batch)
                        row = {
                            "update_index": learner.update_count,
                            "after_episode_index": episode_index,
                            **asdict(update),
                            **{
                                f"sample_count__{cell}": batch.cell_keys.count(cell)
                                for cell in cells
                            },
                        }
                        update_rows.append(row)
                        recorder.training.append(row)
                        if not update.all_finite:
                            raise RuntimeError("continuous learner update became non-finite")
        finally:
            env.close()

    cell_episode_counts = Counter(row["cell_key"] for row in episodes)
    cell_transition_counts = Counter(
        {
            cell: sum(
                row["decision_count"] for row in episodes if row["cell_key"] == cell
            )
            for cell in cells
        }
    )
    cell_phase_counts = {
        cell: Counter(
            round(float(row["initial_phase_rad"]), 12)
            for row in episodes
            if row["cell_key"] == cell
        )
        for cell in cells
    }
    warmup_cells = Counter(row["cell_key"] for row in episodes[:WARMUP_EPISODES])
    gaze_sources = {
        int(row["gaze_source_sequence_index"]) for row in episodes
    }
    structure_gates = {
        "exact_declared_complete_training_episodes": len(episodes) == TRAIN_EPISODES
        and all(row["completed_by_time_limit"] for row in episodes),
        "exact_declared_training_decisions": sum(
            row["decision_count"] for row in episodes
        )
        == TRAIN_EPISODES * 50,
        "exact_declared_training_physical_samples": sum(
            row["physical_step_count"] for row in episodes
        )
        == TRAIN_EPISODES * 1250,
        "all_training_values_finite": all(
            row["finite"] and not row["numerical_failure"] for row in episodes
        )
        and all(row["all_finite"] for row in update_rows),
        "no_training_robot_force_limit": all(
            row["robot_force_limit_count"] == 0 for row in episodes
        ),
        "declared_cells_equal_four_episodes": len(cell_episode_counts) == cell_count
        and set(cell_episode_counts.values()) == {len(PHASES)},
        "declared_cells_equal_two_hundred_transitions": len(cell_transition_counts) == cell_count
        and set(cell_transition_counts.values()) == {200},
        "four_phases_once_per_cell": all(
            len(counts) == 4 and set(counts.values()) == {1}
            for counts in cell_phase_counts.values()
        ),
        "warmup_zero_update_one_episode_per_cell": first_update_after_episode
        == WARMUP_EPISODES - 1
        and len(warmup_cells) == cell_count
        and set(warmup_cells.values()) == {1},
        "exact_declared_joint_updates": learner.update_count == EXPECTED_UPDATES,
        "every_update_samples_declared_count_per_cell": all(
            sampled_counts[cell] == EXPECTED_UPDATES * PER_CELL_BATCH
            for cell in cells
        ),
        "replay_contains_all_declared_transitions": len(replay)
        == TRAIN_EPISODES * 50,
        "training_gaze_sources_isolated": gaze_sources.issubset(set(range(36))),
        "training_full_ordered_trace_complete": all(
            row["decision_count"] == 50
            and all(
                item["physical_trace_row_count"] == 25
                for item in row["decision_trace"]
            )
            for row in episodes
        ),
    }
    assert_patient_specific_primary_gates(structure_gates)
    response_coverage = therapeutic._response_coverage(episodes)
    return learner, {
        "episode_count": len(episodes),
        "decision_count": sum(row["decision_count"] for row in episodes),
        "physical_sample_count": sum(row["physical_step_count"] for row in episodes),
        "replay_size": len(replay),
        "joint_update_count": learner.update_count,
        "first_update_after_episode_index": first_update_after_episode,
        "cell_episode_counts": dict(cell_episode_counts),
        "cell_transition_counts": dict(cell_transition_counts),
        "cell_phase_counts": {
            cell: {str(key): value for key, value in counts.items()}
            for cell, counts in cell_phase_counts.items()
        },
        "replay_sample_counts": dict(sampled_counts),
        "gaze_sources": sorted(gaze_sources),
        "final_update": update_rows[-1],
        "response_coverage": response_coverage,
        "integrity_gates": structure_gates,
        "episodes": [_compact_episode(row) for row in episodes],
    }


def _evaluate(
    config: Any, learner: ContinuousTaskFirstSAC, recorder: RunRecorder
) -> dict[str, Any]:
    env = previous._env(
        config, training=False, record_paper_physical_trace=True
    )
    episodes = []
    try:
        for episode_index in range(9):
            episodes.append(
                _run_episode(
                    env=env,
                    config=config,
                    learner=learner,
                    replay=None,
                    recorder=recorder,
                    episode_index=episode_index,
                    split="validation",
                    exploration_targets=None,
                    deterministic=True,
                    reset_seed=(
                        VALIDATION_SCHEDULER_SEED if episode_index == 0 else None
                    ),
                )
            )
    finally:
        env.close()
    phase_rows = [phase_analysis._episode_phase_metrics(row) for row in episodes]
    aggregate = phase_analysis._aggregate(phase_rows)
    return {
        "episode_count": len(episodes),
        "phase_metrics": phase_rows,
        "aggregate": aggregate,
        "episodes": [_compact_episode(row) for row in episodes],
        "full_episodes_runtime_only": episodes,
    }


def _paired_reference(validation: dict[str, Any]) -> dict[str, Any]:
    source = json.loads(OLD_REPORT.read_text(encoding="utf-8"))
    fixed_episodes = source["validation"]["fixed_k30"]["episodes"]
    rule_episodes = source["validation"]["rule_aan"]["episodes"]
    discrete_episodes = source["validation"]["learned"]["episodes"]
    continuous_episodes = validation["full_episodes_runtime_only"]
    expected = [
        {
            "cell_key": row["cell_key"],
            "episode_seed": row["episode_seed"],
            "gaze_sequence": row["gaze_source_sequence_index"],
            "gaze_start": row["gaze_source_start_index"],
            "initial_phase_rad": row["initial_phase_rad"],
        }
        for row in fixed_episodes
    ]
    actual = [
        {
            "cell_key": row["cell_key"],
            "episode_seed": row["episode_seed"],
            "gaze_sequence": row["gaze_source_sequence_index"],
            "gaze_start": row["gaze_source_start_index"],
            "initial_phase_rad": row["initial_phase_rad"],
        }
        for row in continuous_episodes
    ]
    return {
        "provenance_exactly_paired": actual == expected,
        "fixed_k30": phase_analysis._aggregate(
            [phase_analysis._episode_phase_metrics(row) for row in fixed_episodes]
        ),
        "rule_aan": phase_analysis._aggregate(
            [phase_analysis._episode_phase_metrics(row) for row in rule_episodes]
        ),
        "discrete_policy": phase_analysis._aggregate(
            [phase_analysis._episode_phase_metrics(row) for row in discrete_episodes]
        ),
        "source_report": str(OLD_REPORT.resolve()),
        "source_report_sha256": _sha256(OLD_REPORT),
    }


def _validation_gates(
    validation: dict[str, Any], reference: dict[str, Any]
) -> tuple[dict[str, bool], dict[str, bool]]:
    continuous = validation["aggregate"]
    fixed = reference["fixed_k30"]
    episodes = validation["episodes"]
    scientific = {
        "all_nine_continuous_sessions_recovered": continuous["recovery_rate"] == 1.0,
        "continuous_excess_area_lower_than_k30_reference": continuous[
            "equal_weight_mean_normalized_excess_error_area_seconds"
        ]
        < fixed["equal_weight_mean_normalized_excess_error_area_seconds"],
        "qualified_patient_support_not_lower_than_k30_reference": continuous[
            "equal_weight_mean_qualified_patient_mean_task_support_n"
        ]
        >= fixed["equal_weight_mean_qualified_patient_mean_task_support_n"],
        "qualified_robot_support_lower_than_k30_reference": continuous[
            "equal_weight_mean_qualified_robot_mean_task_support_n"
        ]
        < fixed["equal_weight_mean_qualified_robot_mean_task_support_n"],
        "every_session_enters_therapy_and_executes_actor": all(
            row["entered_therapy"] and row["executed_feasible_actor_proposal"]
            for row in episodes
        ),
    }
    stability = {
        "continuous_block_end_total_variation_below_discrete_reference": float(
            np.mean(
                [row["block_end_applied_residual_total_variation"] for row in episodes]
            )
        )
        < DISCRETE_TV_REFERENCE,
        "no_qualified_three_block_full_range_round_trip": sum(
            row["qualified_full_range_three_block_round_trip_count"]
            for row in episodes
        )
        == 0,
        "physical_residual_rate_within_existing_limit": max(
            row["maximum_physical_residual_rate_per_second"] for row in episodes
        )
        <= 5.0 + 1e-9,
    }
    assert_patient_specific_primary_gates({**scientific, **stability})
    return scientific, stability


def _save_checkpoint(config: Any, learner: ContinuousTaskFirstSAC, status: str) -> None:
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "scope": "continuous nine-cell mechanism diagnostic checkpoint",
            "status": status,
            "model_retained_for_deployment": False,
            "contract_sha256": _sha256(CONTRACT),
            "runner_sha256": _sha256(Path(__file__)),
            "history_steps": HISTORY_STEPS,
            "seeds": {
                "training": TRAIN_SEED,
                "scheduler": TRAIN_SCHEDULER_SEED,
                "scenario": TRAIN_SCENARIO_SEED,
                "exploration": EXPLORATION_SEED,
                "validation_scheduler": VALIDATION_SCHEDULER_SEED,
                "validation_scenario": VALIDATION_SCENARIO_SEED,
            },
            "learner": learner.state_dict(),
        },
        CHECKPOINT,
    )


def _initial_manifest() -> dict[str, Any]:
    return {
        "project": "V10",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__)),
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "seeds": {
            "training": TRAIN_SEED,
            "scheduler": TRAIN_SCHEDULER_SEED,
            "scenario": TRAIN_SCENARIO_SEED,
            "exploration": EXPLORATION_SEED,
            "validation_scheduler": VALIDATION_SCHEDULER_SEED,
            "validation_scenario": VALIDATION_SCENARIO_SEED,
        },
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }


def _write_inventory(paths: Iterable[Path], counts: dict[str, int]) -> None:
    entries = []
    for path in paths:
        if path.exists():
            entries.append(
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    _write_json(INVENTORY, {"counts": counts, "artifacts": entries})


def preflight() -> dict[str, Any]:
    config = k30._temporary_k30_config()
    if config.base_k_n_per_m != 30.0:
        raise RuntimeError("preflight did not load K30")
    cells = _declared_cells()
    scenario_contract = all(
        len(_training_cycle_scenarios(cycle)) == len(cells)
        for cycle in range(len(PHASES))
    )
    phase_contract = all(
        {
            round(scenario.initial_phase_rad, 12)
            for cycle in range(len(PHASES))
            for scenario in _training_cycle_scenarios(cycle)
            if _cell_key(scenario.ability, scenario.response_branch) == cell
        }
        == {round(value, 12) for value in PHASES}
        for cell in cells
    )
    with tempfile.TemporaryDirectory(prefix="v10_continuous_smoke_") as temporary:
        recorder = RunRecorder(root=Path(temporary))
        env = _cycle_env(config, 0, record=True)
        try:
            observation, reset_info = env.reset(seed=_cycle_scheduler_seed(0))
            action = float(_exploration_targets(0)[0])
            next_observation, _, terminated, truncated, info = env.step(
                np.asarray([action], dtype=np.float32)
            )
            supervisor = MeasuredTaskModeSupervisor(TOLERANCE_M)
            next_mode = supervisor.observe_completed_block(
                float(np.median(info["macro_tracking_errors_m"]))
            ).current_mode
            reward, components = qualified_block_therapeutic_reward(
                block_median_error_m=float(np.median(info["macro_tracking_errors_m"])),
                patient_support_impulse_n_s=float(
                    info["macro_patient_active_task_support_impulse_n_s"]
                ),
                robot_support_impulse_n_s=float(
                    info["macro_robot_task_support_impulse_n_s"]
                ),
                executed_residual=float(np.asarray(info["policy_action"])[0]),
                previous_executed_residual=0.0,
            )
            row = _continuous_trace_row(
                config=config,
                decision_index=0,
                start_observation=observation,
                next_observation=next_observation,
                requested_normalized=action,
                therapeutic_reward=reward,
                reward_components=components,
                info=info,
                mode=TaskMode.RECOVERY,
                next_mode=next_mode,
                selection_mode="preflight_exploration",
                policy_decision=None,
            )
            recorder.append_decision(
                row,
                split="preflight",
                episode_index=0,
                cell_key=_cell_key(
                    reset_info["episode_initial_ability"],
                    reset_info["training_response_branch"],
                ),
            )
            smoke_complete = bool(
                not terminated
                and not truncated
                and row["physical_sample_count"] == 25
                and len(row["paper_physical_trace"]) == 25
            )
        finally:
            env.close()
            recorder.close()
        reload_complete = bool(
            np.load(recorder.physical_npz)["tracking_error_m"].shape == (25,)
            and np.load(recorder.decision_npz)["decision_index"].shape == (1,)
        )
    gates = {
        "declared_cell_count_matches_ability_branch_product": len(cells)
        == len(ABILITIES) * len(BRANCHES),
        "each_cycle_has_every_declared_cell": scenario_contract,
        "every_cell_has_four_phases": phase_contract,
        "single_block_recording_smoke_complete": smoke_complete,
        "recording_artifacts_reload": reload_complete,
    }
    return {"gates": gates, "all_passed": all(gates.values())}


def run() -> dict[str, Any]:
    existing = [str(path) for path in ARTIFACT_PATHS if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite artifacts: " + ", ".join(existing))
    preflight_result = preflight()
    if not preflight_result["all_passed"]:
        raise RuntimeError("preflight failed before formal collection")
    torch.set_num_threads(1)
    started = time.perf_counter()
    manifest = _initial_manifest()
    manifest["preflight"] = preflight_result
    _write_json(MANIFEST, manifest)
    recorder = RunRecorder()
    config = k30._temporary_k30_config()
    learner: ContinuousTaskFirstSAC | None = None
    try:
        learner, training = _train(config, recorder)
        training_passed = all(training["integrity_gates"].values())
        _save_checkpoint(
            config,
            learner,
            "training_structure_passed" if training_passed else "training_structure_failed",
        )
        if not training_passed:
            report = {
                "project": "V10",
                "status": "stopped_training_integrity_failure",
                "all_gates_passed": False,
                "preflight": preflight_result,
                "training": training,
                "failed_training_gates": [
                    name
                    for name, passed in training["integrity_gates"].items()
                    if not passed
                ],
            }
        else:
            validation = _evaluate(config, learner, recorder)
            reference = _paired_reference(validation)
            scientific, stability = _validation_gates(validation, reference)
            validation_compact = dict(validation)
            validation_compact.pop("full_episodes_runtime_only")
            integrity = {
                "validation_exact_nine_complete_sessions": validation[
                    "episode_count"
                ]
                == 9
                and all(
                    row["completed_by_time_limit"]
                    and row["finite"]
                    and not row["numerical_failure"]
                    for row in validation["episodes"]
                ),
                "no_validation_robot_force_limit": all(
                    row["robot_force_limit_count"] == 0
                    for row in validation["episodes"]
                ),
                "validation_provenance_exactly_paired": reference[
                    "provenance_exactly_paired"
                ],
                "validation_gaze_sources_isolated": {
                    row["gaze_source_sequence_index"]
                    for row in validation["episodes"]
                }.issubset(set(range(48, 57))),
                "validation_full_ordered_trace_complete": all(
                    row["decision_count"] == 50
                    and row["physical_step_count"] == 1250
                    for row in validation["episodes"]
                ),
            }
            assert_patient_specific_primary_gates(
                {**integrity, **scientific, **stability}
            )
            passed = all(integrity.values()) and all(scientific.values()) and all(
                stability.values()
            )
            _save_checkpoint(
                config,
                learner,
                "continuous_mechanism_passed" if passed else "scientific_gate_failed",
            )
            report = {
                "project": "V10",
                "created_at": datetime.now().astimezone().isoformat(),
                "status": "passed" if passed else "stopped_scientific_failure",
                "scope": "approved continuous nine-cell mechanism reproduction",
                "contract": str(CONTRACT.resolve()),
                "contract_sha256": _sha256(CONTRACT),
                "configuration_revision": CONFIGURATION_REVISION,
                "observation_contract": OBSERVATION_CONTRACT_VERSION,
                "observation_profile": config.observation_profile,
                "action_contract": ACTION_CONTRACT_VERSION,
                "action_profile": config.action_profile,
                "preflight": preflight_result,
                "training": training,
                "validation": validation_compact,
                "paired_reference": reference,
                "integrity_gates": integrity,
                "scientific_gates": scientific,
                "stability_gates": stability,
                "all_training_gates_passed": training_passed,
                "all_validation_integrity_gates_passed": all(integrity.values()),
                "all_scientific_gates_passed": all(scientific.values()),
                "all_stability_gates_passed": all(stability.values()),
                "all_gates_passed": passed,
                "model_retained_for_deployment": False,
                "checkpoint_scope": "nine-cell continuous mechanism diagnostic",
                "runtime_seconds": float(time.perf_counter() - started),
                "next_step_policy": (
                    "design held-out ability and participation generalization"
                    if passed
                    else "stop; preserve traces; no automatic tuning or scientific rerun"
                ),
            }
        _write_json(REPORT, report)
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
        recorder.close()
        if REPORT.exists():
            final = json.loads(REPORT.read_text(encoding="utf-8"))
            manifest.update(
                {
                    "status": final["status"],
                    "ended_at": datetime.now().astimezone().isoformat(),
                    "runtime_seconds": float(time.perf_counter() - started),
                    "all_gates_passed": bool(final.get("all_gates_passed", False)),
                }
            )
            _write_json(MANIFEST, manifest)
        counts = {
            "physical_rows": recorder.physical_count,
            "decision_rows": recorder.decision_count,
            "episode_rows": len(recorder.episodes),
            "training_rows": len(recorder.training),
            "event_rows": len(recorder.events),
        }
        _write_inventory(
            [
                REPORT,
                CHECKPOINT,
                MANIFEST,
                PHYSICAL_NPZ,
                PHYSICAL_JSONL,
                DECISION_NPZ,
                DECISION_JSONL,
                EVENTS_CSV,
                EPISODES_CSV,
                TRAINING_CSV,
            ],
            counts,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight()
        print(json.dumps(result, indent=2))
        return 0 if result["all_passed"] else 2
    report = run()
    summary = {
        "status": report["status"],
        "all_gates_passed": report.get("all_gates_passed", False),
        "failed_training_gates": [
            name
            for name, passed in report.get("training", {})
            .get("integrity_gates", {})
            .items()
            if not passed
        ],
        "failed_scientific_gates": [
            name
            for name, passed in report.get("scientific_gates", {}).items()
            if not passed
        ],
        "failed_stability_gates": [
            name
            for name, passed in report.get("stability_gates", {}).items()
            if not passed
        ],
        "report": str(REPORT),
        "checkpoint": str(CHECKPOINT),
    }
    print(json.dumps(summary, indent=2))
    return 0 if report.get("all_gates_passed", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
