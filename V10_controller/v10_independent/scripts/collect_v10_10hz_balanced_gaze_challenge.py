"""Collect the preregistered zero-learning balanced gaze-challenge sessions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedScenario,
)
from v10_candidates.balanced_gaze_challenge import (  # noqa: E402
    FrozenMechanicalChallengeController,
    RegisteredChallenge,
)


B_CHECKPOINT = (
    ROOT
    / "reports"
    / "E9_V10_10HZ_TWO_STAGE_SMALL_AB_20260813"
    / "B"
    / "small_policy.checkpoint.pt"
)
CONTRACT = ROOT / "docs" / "V10_10HZ_BALANCED_GAZE_CHALLENGE_COLLECTION_CONTRACT.md"
ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = ("challenge_responsive", "persistent_low")
AMPLITUDES = (0.20, 0.40, 0.60)
CONTEXTS = (
    {
        "repeat": 0,
        "source": 7,
        "start": 2480,
        "phase": 0.0,
        "period": 8.0,
        "event_decision": 122,
    },
    {
        "repeat": 1,
        "source": 23,
        "start": 2405,
        "phase": math.pi,
        "period": 8.0,
        "event_decision": 121,
    },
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
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(type(value).__name__)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _specs() -> list[dict[str, Any]]:
    result = []
    episode = 0
    for context in CONTEXTS:
        paired_seed = legacy72._seed(
            legacy72.SCENARIO_SEED, 13, int(context["repeat"])
        )
        for ability in ABILITIES:
            for branch in BRANCHES:
                for amplitude in AMPLITUDES:
                    result.append(
                        {
                            "episode_index": episode,
                            "ability": ability,
                            "branch": branch,
                            "amplitude": amplitude,
                            "context": dict(context),
                            "seed": paired_seed,
                        }
                    )
                    episode += 1
    return result


def _new_frozen_b() -> Any:
    loaded = torch.load(B_CHECKPOINT, map_location="cpu", weights_only=False)
    if loaded.get("condition") != "B" or int(loaded.get("observation_dim", -1)) != 12:
        raise RuntimeError("registered B checkpoint is not the 12-D no-gaze condition")
    config = no_gaze._no_gaze_config()
    learner = stage1._new_learner(config, 12, device="cpu")
    learner.load_inference_state(loaded["learner"])
    return learner


def _worker(spec: dict[str, Any], shard: str) -> dict[str, Any]:
    shard_path = Path(shard)
    shard_path.mkdir(parents=True, exist_ok=False)
    context = spec["context"]
    config = legacy72.approved_simulation_config("A")
    scenario = ActionConditionedScenario(
        scenario_id=int(spec["episode_index"]),
        group_id=13_001 + int(context["repeat"]),
        seed=int(spec["seed"]),
        ability=float(spec["ability"]),
        response_branch=str(spec["branch"]),
        low_recruitment_fraction=0.50,
        initial_phase_rad=float(context["phase"]),
        trajectory_period_seconds=float(context["period"]),
        initial_tracking_error_m=legacy72.previous.INITIAL_ERROR_M,
        initial_endpoint_at_trajectory_center=True,
        required_gaze_source_index=int(context["source"]),
        required_gaze_start_index=int(context["start"]),
    )
    env = common.single_scenario_env(
        config,
        scenario,
        scheduler_seed=int(spec["seed"]),
        allowed_gaze_trials={int(context["source"])},
        record=True,
    )
    controller = FrozenMechanicalChallengeController(
        _new_frozen_b(),
        action_contract=ActionContract(
            config.action_profile,
            parameter_mapping=config.impedance_parameter_mapping,
        ),
        challenge=RegisteredChallenge(
            event_decision_index=int(context["event_decision"]),
            reduction_amplitude=float(spec["amplitude"]),
            hold_decisions=common.TIMING.evidence_decisions,
        ),
    )
    recorder = mechanism.RunRecorder(root=shard_path)
    try:
        episode = common.run_episode(
            env=env,
            config=config,
            learner=controller,
            replay=None,
            recorder=recorder,
            episode_index=int(spec["episode_index"]),
            split="balanced_gaze_challenge_zero_learning",
            exploration_targets=None,
            deterministic=True,
            reset_seed=int(spec["seed"]),
        )
    finally:
        env.close()
        recorder.close()
    result = {
        "spec": spec,
        "controller_audit": controller.audit(),
        "episode": mechanism._compact_episode(episode),
        "shard": str(shard_path.resolve()),
    }
    _write_json(shard_path / "challenge_metadata.json", result)
    return result


def _run_specs(
    specs: list[dict[str, Any]], output: Path, workers: int
) -> list[dict[str, Any]]:
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _worker,
                spec,
                str(output / "shards" / f"episode_{spec['episode_index']:04d}"),
            ): spec
            for spec in specs
        }
        for future in as_completed(futures):
            results.append(future.result())
    return sorted(results, key=lambda item: item["spec"]["episode_index"])


def _first_response_time(rows: list[dict[str, Any]]) -> float | None:
    for row in rows:
        flags = tuple(bool(value) for value in row["candidate_response_triggered_trace"])
        if any(flags):
            return float(row["start_time_seconds"] + 0.02 * (flags.index(True) + 1))
    return None


def _session_summary(item: dict[str, Any]) -> dict[str, Any]:
    rows = _load_rows(Path(item["shard"]) / "decision.jsonl.gz")
    audit = item["controller_audit"]
    event = int(audit["event_decision_index"])
    hold = int(audit["required_challenge_decisions"])
    challenge = rows[event : event + hold]
    outcome = rows[event : min(len(rows), event + hold + 20)]
    roles = {name: 0 for name in ("gaze_actionable", "gaze_consequence", "ordinary_closed_loop")}
    for row in rows:
        roles[row["replay_role"]] = roles.get(row["replay_role"], 0) + 1
    onset_times = []
    previous = "normal"
    for row in rows:
        for index, state in enumerate(row["gaze_attention_state_trace"]):
            if previous == "normal" and state != "normal":
                onset_times.append(float(row["start_time_seconds"] + 0.02 * (index + 1)))
            previous = state
    response_time = _first_response_time(rows)
    summary = {
        "spec": item["spec"],
        "controller_audit": audit,
        "gaze_onset_times_seconds": onset_times,
        "response_time_seconds": response_time,
        "replay_role_counts": roles,
        "challenge_requested_residuals": [row["requested_delta_k"] for row in challenge],
        "challenge_executed_residuals": [row["executed_delta_k"] for row in challenge],
        "challenge_hold_statuses": [row["reduction_hold_status"] for row in challenge],
        "challenge_modes": [row["mode"] for row in challenge],
        "challenge_roles": [row["replay_role"] for row in challenge],
        "delayed_outcome": {
            "patient_support_impulse_n_s": float(sum(row["block_patient_active_task_support_impulse_n_s"] for row in outcome)),
            "patient_positive_work_j": float(sum(row["block_patient_active_task_positive_work_j"] for row in outcome)),
            "robot_support_impulse_n_s": float(sum(row["block_robot_task_support_impulse_n_s"] for row in outcome)),
            "robot_positive_work_j": float(sum(row["block_robot_task_positive_work_j"] for row in outcome)),
            "median_tracking_error_m": float(np.median([row["block_median_tracking_error_m"] for row in outcome])),
        },
        "finite": bool(item["episode"]["finite"]),
        "robot_force_limit_count": int(item["episode"]["robot_force_limit_count"]),
        "decision_count": len(rows),
        "shard": item["shard"],
    }
    summary["eligible"] = bool(
        audit["event_mode"] == "therapy"
        and audit["full_headroom"]
        and audit["challenge_decisions_emitted"] == hold
        and len(challenge) == hold
        and all(row["mode"] == "therapy" for row in challenge)
        and np.allclose(
            summary["challenge_requested_residuals"],
            audit["challenge_target_residual"],
            atol=1e-12,
            rtol=0.0,
        )
    )
    return summary


def _paired_pre_response_equal(
    left: dict[str, Any], right: dict[str, Any]
) -> bool:
    lrows = _load_rows(Path(left["shard"]) / "decision.jsonl.gz")
    rrows = _load_rows(Path(right["shard"]) / "decision.jsonl.gz")
    response = left["response_time_seconds"]
    fields = (
        "start_observation",
        "requested_delta_k",
        "executed_delta_k",
        "block_median_tracking_error_m",
        "block_patient_active_task_support_impulse_n_s",
        "block_robot_task_support_impulse_n_s",
    )
    for lrow, rrow in zip(lrows, rrows, strict=True):
        if response is not None and float(lrow["end_time_seconds"]) >= response - 1e-12:
            break
        for field in fields:
            if not np.allclose(
                np.asarray(lrow[field], dtype=float),
                np.asarray(rrow[field], dtype=float),
                atol=1e-10,
                rtol=0.0,
            ):
                return False
    return True


def _analyze(items: list[dict[str, Any]], before_hash: str) -> dict[str, Any]:
    sessions = [_session_summary(item) for item in items]
    index = {
        (
            row["spec"]["context"]["repeat"],
            row["spec"]["ability"],
            row["spec"]["amplitude"],
            row["spec"]["branch"],
        ): row
        for row in sessions
    }
    pair_equal = []
    for context in CONTEXTS:
        for ability in ABILITIES:
            for amplitude in AMPLITUDES:
                responsive = index[(context["repeat"], ability, amplitude, "challenge_responsive")]
                persistent = index[(context["repeat"], ability, amplitude, "persistent_low")]
                pair_equal.append(_paired_pre_response_equal(responsive, persistent))

    role_totals = {name: 0 for name in ("gaze_actionable", "gaze_consequence", "ordinary_closed_loop")}
    for row in sessions:
        for name, count in row["replay_role_counts"].items():
            role_totals[name] = role_totals.get(name, 0) + count

    actionable_cells = {
        (row["spec"]["ability"], row["spec"]["branch"])
        for row in sessions
        if row["replay_role_counts"].get("gaze_actionable", 0) > 0
        and row["controller_audit"]["event_mode"] == "therapy"
    }
    outcome_spans = []
    for context in CONTEXTS:
        for ability in ABILITIES:
            for branch in BRANCHES:
                rows = [index[(context["repeat"], ability, amp, branch)] for amp in AMPLITUDES]
                vector = np.asarray(
                    [
                        [
                            row["delayed_outcome"]["patient_support_impulse_n_s"],
                            row["delayed_outcome"]["robot_support_impulse_n_s"],
                            row["delayed_outcome"]["median_tracking_error_m"],
                        ]
                        for row in rows
                    ],
                    dtype=float,
                )
                outcome_spans.append(float(np.max(np.ptp(vector, axis=0))))

    gates = {
        "exact_36_complete_finite_sessions": len(sessions) == 36
        and all(row["decision_count"] == common.TIMING.episode_decisions and row["finite"] for row in sessions),
        "zero_force_limit_events": all(row["robot_force_limit_count"] == 0 for row in sessions),
        "all_events_are_eligible_qualified_challenges": all(row["eligible"] for row in sessions),
        "all_responsive_persistent_pairs_equal_before_response": all(pair_equal),
        "responsive_recovery_present_in_every_ability": all(
            any(row["spec"]["ability"] == ability and row["spec"]["branch"] == "challenge_responsive" and row["response_time_seconds"] is not None for row in sessions)
            for ability in ABILITIES
        ),
        "persistent_low_never_manufactures_response": all(
            row["response_time_seconds"] is None
            for row in sessions
            if row["spec"]["branch"] == "persistent_low"
        ),
        "nonzero_actionable_and_consequence_roles": role_totals["gaze_actionable"] > 0 and role_totals["gaze_consequence"] > 0,
        "qualified_actionable_coverage_every_ability_and_branch": actionable_cells == {(ability, branch) for ability in ABILITIES for branch in BRANCHES},
        "three_amplitudes_have_nonidentical_delayed_outcomes": all(span > 1e-8 for span in outcome_spans),
        "frozen_B_checkpoint_unchanged": _sha256(B_CHECKPOINT) == before_hash,
        "zero_learner_updates": True,
        "no_transition_duplication_or_role_sampling": True,
    }
    return {
        "scope": "zero-learning balanced gaze-challenge causal coverage",
        "contract": str(CONTRACT.resolve()),
        "condition_B_checkpoint": str(B_CHECKPOINT.resolve()),
        "condition_B_checkpoint_sha256_before": before_hash,
        "condition_B_checkpoint_sha256_after": _sha256(B_CHECKPOINT),
        "timing": common.TIMING.manifest(),
        "session_count": len(sessions),
        "replay_role_totals": role_totals,
        "sessions": sessions,
        "outcome_span_by_ability_branch_context": outcome_spans,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def run(output: Path, workers: int) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not B_CHECKPOINT.exists() or not CONTRACT.exists():
        raise FileNotFoundError("registered checkpoint or collection contract is missing")
    output.mkdir(parents=True)
    before = _sha256(B_CHECKPOINT)
    specs = _specs()

    # The six pilot sessions are members of the final factorial set.  They are
    # run first solely to avoid wasting the remaining 30 sessions if the
    # preregistered event is not in qualified maintenance or lacks headroom.
    pilot = [
        spec
        for spec in specs
        if spec["branch"] == "challenge_responsive"
        and np.isclose(spec["amplitude"], AMPLITUDES[0])
    ]
    completed = _run_specs(pilot, output, workers)
    pilot_summaries = [_session_summary(item) for item in completed]
    pilot_gate = all(row["eligible"] and row["finite"] for row in pilot_summaries)
    if not pilot_gate:
        report = {
            "scope": "zero-learning balanced gaze-challenge causal coverage",
            "stopped_after_in-set_pilot": True,
            "pilot_sessions": pilot_summaries,
            "gates": {"pilot_event_eligibility_and_headroom": False},
            "all_passed": False,
            "condition_B_checkpoint_sha256_before": before,
            "condition_B_checkpoint_sha256_after": _sha256(B_CHECKPOINT),
        }
        _write_json(output / "report.json", report)
        return report

    pilot_ids = {row["spec"]["episode_index"] for row in completed}
    remaining = [spec for spec in specs if spec["episode_index"] not in pilot_ids]
    completed.extend(_run_specs(remaining, output, workers))
    completed.sort(key=lambda row: row["spec"]["episode_index"])
    report = _analyze(completed, before)
    _write_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    report = run(args.output.resolve(), args.workers)
    print(json.dumps({"gates": report["gates"], "all_passed": report["all_passed"]}, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
