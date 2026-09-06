"""Frozen balanced and gaze-timing gate for delayed-feasibility small A."""

from __future__ import annotations

import argparse
import copy
import gzip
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

import analyze_v10_gaze_outcome_conditioned_small_gate as outcome  # noqa: E402
import evaluate_v10_10hz_a_only_gaze_response_small as immediate  # noqa: E402
import evaluate_v10_10hz_matched_exploration_small_a as old  # noqa: E402
import evaluate_v10_10hz_paired_gaze_causal_small_a as causal  # noqa: E402
import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import run_v10_gaze_balanced_ability_participation_frozen_gate as balanced  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.delayed_feasible_gaze_task_first_sac import (  # noqa: E402
    DELAYED_HORIZON_STEPS,
    DeviceDelayedFeasibleGazeTaskFirstSAC,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)
from v10_env.approved_simulation import assert_approved_simulation_config  # noqa: E402


TRAINED = (
    ROOT
    / "reports"
    / "GAZE_DELAYED_FEASIBILITY_SMALL_A_20260814"
    / "delayed_feasibility_small_a.checkpoint.pt"
)
TRAINING_REPORT = TRAINED.parent / "training_report.json"
CONTRACT = ROOT / "docs" / "V10_GAZE_DELAYED_FEASIBILITY_PROCESSOR_PROPOSAL.md"
OUTPUT_DEFAULT = (
    ROOT / "reports" / "GAZE_DELAYED_FEASIBILITY_SMALL_A_GATE_20260814"
)
SCOPE_NAME = "frozen delayed-feasibility A regression gate"
E9_B = ROOT / "reports" / "E9_V10_10HZ_TWO_STAGE_SMALL_AB_20260813" / "paired_evaluation"
ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = ("challenge_responsive", "persistent_low")
GRID_FLOOR = -0.8


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _learner():
    trained = torch.load(TRAINED, map_location="cpu", weights_only=False)
    base_path = Path(trained["base_B_checkpoint"])
    causal_path = Path(trained["base_causal_A_checkpoint"])
    if _sha256(base_path) != trained["base_B_checkpoint_sha256"]:
        raise RuntimeError("frozen B changed after delayed-feasibility training")
    if _sha256(causal_path) != trained["base_causal_A_checkpoint_sha256"]:
        raise RuntimeError("frozen causal A changed after delayed-feasibility training")
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    config = legacy72.approved_simulation_config("A")
    learner = DeviceDelayedFeasibleGazeTaskFirstSAC(
        base_training_state=base["learner"],
        action_contract=ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping),
        seed=legacy72.TRAIN_SEED,
        gamma=float(common.TIMING.learner_gamma) ** DELAYED_HORIZON_STEPS,
        hidden_dim=48,
        adapter_hidden_dim=32,
        delayed_hidden_dim=32,
        device="cpu",
    )
    learner.load_inference_state(trained["learner"])
    b = stage1._new_learner(no_gaze._no_gaze_config(), 12, device="cpu")
    b.load_inference_state(base["learner"])
    return learner, b, base_path, causal_path


def _rows(shard: Path) -> list[dict[str, Any]]:
    with gzip.open(shard / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _B_fallback_over_window(
    rows: list[dict[str, Any]], onset: float, seconds: float = 4.0
) -> bool:
    window = [
        row
        for row in rows
        if onset <= float(row["start_time_seconds"]) < min(25.0, onset + seconds)
    ]
    return bool(
        window
        and all(
            bool(row.get("B_fallback_used", False))
            and np.isclose(
                float(row["requested_delta_k"]),
                float(row["base_B_residual_target"]),
                atol=1e-10,
                rtol=0.0,
            )
            for row in window
        )
    )


def _pair_result(
    responsive: list[dict[str, Any]],
    persistent: list[dict[str, Any]],
    onset: float,
) -> dict[str, Any]:
    response_time = outcome._response_time(responsive)
    equal_before = balanced._equal_before_response(
        responsive, persistent, response_time
    )
    if response_time is not None:
        continuation = outcome._post_response_outcome(
            responsive, persistent, response_time
        )
    else:
        left = outcome._summary(responsive, onset, min(25.0, onset + 4.0))
        right = outcome._summary(persistent, onset, min(25.0, onset + 4.0))
        exact_B = _B_fallback_over_window(responsive, onset) and _B_fallback_over_window(
            persistent, onset
        )
        both_floor_qualified = bool(
            left["lower_endpoint_fraction"] == 1.0
            and right["lower_endpoint_fraction"] == 1.0
            and left["qualified_fraction"] == 1.0
            and right["qualified_fraction"] == 1.0
        )
        task_priority = bool(
            (
                left["tracking_override_fraction"] > 0.0
                or right["tracking_override_fraction"] > 0.0
            )
            and left["qualified_fraction"] == 1.0
            and right["qualified_fraction"] == 1.0
        )
        if exact_B:
            route = "no_delayed_feasible_challenge_preserve_B"
        elif both_floor_qualified:
            route = "same_low_action_admissible"
        elif task_priority:
            route = "task_priority_interruption"
        else:
            route = "unresolved_no_response"
        continuation = {
            "route": route,
            "responsive": left,
            "persistent": right,
            "exact_B_fallback": exact_B,
            "passed": bool(exact_B or both_floor_qualified or task_priority),
        }
    return {
        "response_time_seconds": response_time,
        "paths_equal_before_response": equal_before,
        "continuation": continuation,
        "consequence_dependent_continuation": continuation["route"]
        == "measured_nonresponse_restoration",
        "passed": bool(equal_before and continuation["passed"]),
    }


def _templates(registration: dict[str, Any]) -> list[dict[str, Any]]:
    return balanced._templates(registration)


def _balanced_gate(
    learner: Any, output: Path, normal: dict[str, Any]
) -> tuple[dict[str, Any], dict[tuple[str, float, str], Path]]:
    registration = json.loads(old.REGISTRATION.read_text(encoding="utf-8"))
    templates = _templates(registration)
    shards: dict[tuple[str, float, str], Path] = {}
    sessions: dict[tuple[str, float, str], dict[str, Any]] = {}
    for context_index, template in enumerate(templates, start=1):
        context = (
            f"context_{context_index}_source{template['source_index']}"
            f"_start{template['source_start_index']}"
        )
        onset = float(template["event_onset_seconds"])
        for ability in ABILITIES:
            traces: dict[str, list[dict[str, Any]]] = {}
            for branch in BRANCHES:
                event = copy.deepcopy(template)
                event["ability"] = ability
                event["response_branch"] = branch
                label = (
                    f"{context}__ability{int(100 * ability):03d}__{branch}"
                )
                shard = output / f"source_{int(template['source_index'])}_{label}"
                if not shard.exists():
                    shard = old._run(
                        learner,
                        event,
                        output,
                        branch=branch,
                        delay=0,
                        label=label,
                    )
                trace = stage1._load_trace(shard)[0]
                shards[(context, ability, branch)] = shard
                traces[branch] = trace
                sessions[(context, ability, branch)] = {
                    "context": context,
                    "ability": ability,
                    "branch": branch,
                    "source_index": int(template["source_index"]),
                    "source_start_index": int(template["source_start_index"]),
                    "registered_onset_seconds": onset,
                    "decision_count": len(trace),
                    "summary": balanced._full_summary(trace, onset),
                    "shard": str(shard.resolve()),
                }
            pair = _pair_result(
                traces["challenge_responsive"], traces["persistent_low"], onset
            )
            sessions[(context, ability, "challenge_responsive")][
                "participation_pair_result"
            ] = pair
    comparisons = balanced._ability_comparisons(sessions)
    participation = [
        value["participation_pair_result"]
        for key, value in sessions.items()
        if key[2] == "challenge_responsive"
    ]
    # Explicit regression against the failure: source-49 low ability must not
    # repeat the delayed-infeasible +1.2 -> -0.8 gaze jump.
    low_source49 = next(
        value
        for key, value in sessions.items()
        if key[0].startswith("context_1_source49")
        and key[1] == 0.20
        and key[2] == "challenge_responsive"
    )
    low_rows = _rows(Path(low_source49["shard"]))
    onset = float(low_source49["registered_onset_seconds"])
    onset_row = next(
        row
        for row in low_rows
        if float(row["start_time_seconds"]) <= onset
        < float(row["end_time_seconds"]) + 1e-12
    )
    low_regression = {
        "base_B_delta_k": float(onset_row["base_B_residual_target"]),
        "selected_delta_k": float(onset_row["requested_delta_k"]),
        "delayed_conservative": onset_row.get("delayed_feasibility_conservative"),
        "B_fallback_used": bool(onset_row.get("B_fallback_used", False)),
        "did_not_repeat_full_range_jump": not bool(
            np.isclose(onset_row["base_B_residual_target"], 1.2, atol=1e-10)
            and np.isclose(onset_row["requested_delta_k"], -0.8, atol=1e-10)
        ),
    }
    gates = {
        "normal_gaze_A_exactly_matches_frozen_B": bool(normal["passed"]),
        "exactly_twelve_equal_count_frozen_sessions": len(sessions) == 12,
        "all_sessions_complete": all(
            value["decision_count"] == 250 for value in sessions.values()
        ),
        "low_ability_full_range_delayed_infeasible_jump_removed": bool(
            low_regression["did_not_repeat_full_range_jump"]
        ),
        "all_participation_pairs_equal_before_response": all(
            value["paths_equal_before_response"] for value in participation
        ),
        "all_participation_pairs_task_consistent": all(
            value["passed"] for value in participation
        ),
        "at_least_one_consequence_dependent_continuation": any(
            value["consequence_dependent_continuation"] for value in participation
        ),
        "no_need_conditioned_ability_inversion": all(
            value["need_conditioned_assistance_consistent"] for value in comparisons
        ),
        "ability_extra_assistance_demonstrated_when_needed": any(
            value["need_conditioned_extra_assistance_demonstrated"]
            for value in comparisons
        ),
    }
    return (
        {
            "sessions": list(sessions.values()),
            "participation_routes": [
                value["continuation"]["route"] for value in participation
            ],
            "ability_comparisons": comparisons,
            "low_source49_regression": low_regression,
            "gates": gates,
            "all_passed": all(gates.values()),
        },
        shards,
    )


def _find_balanced_correct(
    event: dict[str, Any],
    shards: dict[tuple[str, float, str], Path],
) -> Path | None:
    source = int(event["source_index"])
    start = int(event["source_start_index"])
    ability = float(event["ability"])
    for key, path in shards.items():
        context, stored_ability, branch = key
        if (
            branch == "challenge_responsive"
            and np.isclose(stored_ability, ability)
            and f"source{source}_start{start}" in context
        ):
            return path
    return None


def _timing_gate(
    learner: Any,
    output: Path,
    balanced_shards: dict[tuple[str, float, str], Path],
) -> dict[str, Any]:
    registration = json.loads(old.REGISTRATION.read_text(encoding="utf-8"))
    rows = []
    for event in registration["events"]:
        event_id = str(event["event_id"])
        correct_shard = _find_balanced_correct(event, balanced_shards)
        if correct_shard is None:
            correct_shard = old._run(
                learner,
                event,
                output,
                branch="challenge_responsive",
                delay=0,
                label=f"{event_id}__timing_correct",
            )
        shifted_shard = old._run(
            learner,
            event,
            output,
            branch="challenge_responsive",
            delay=stage1.SHIFT_DECISIONS,
            label=f"{event_id}__timing_shifted",
        )
        correct = stage1._load_trace(correct_shard)[0]
        shifted = stage1._load_trace(shifted_shard)[0]
        frozen_B = old._b_trace(event)
        result = immediate._immediate_reduction(correct, shifted, frozen_B)
        rows.append(
            {
                "event_id": event_id,
                "ability": float(event["ability"]),
                "correct_shard": str(correct_shard.resolve()),
                "shifted_shard": str(shifted_shard.resolve()),
                "immediate_reduction": result,
            }
        )
    gates = {
        "exact_four_registered_medium_high_events": len(rows) == 4,
        "correct_gaze_reduces_before_shifted_and_B_on_every_event": all(
            row["immediate_reduction"]["passed"] for row in rows
        ),
    }
    return {"events": rows, "gates": gates, "all_passed": all(gates.values())}


def run(output: Path) -> dict[str, Any]:
    if output.exists() and (output / "report.json").exists():
        raise FileExistsError(output)
    training = json.loads(TRAINING_REPORT.read_text(encoding="utf-8"))
    simulation_config = assert_approved_simulation_config(
        legacy72.approved_simulation_config("A"), "A"
    )
    preflight = {
        "approved_contract_present": CONTRACT.is_file(),
        "small_training_passed": bool(training["all_passed"]),
        "registered_events_present": old.REGISTRATION.is_file(),
    }
    assert_patient_specific_primary_gates(preflight)
    if not all(preflight.values()):
        raise RuntimeError(f"delayed frozen gate preflight failed: {preflight}")
    output.mkdir(parents=True, exist_ok=True)
    learner, b, b_path, causal_path = _learner()
    b_hash = _sha256(b_path)
    causal_hash = _sha256(causal_path)
    delayed_hash = _sha256(TRAINED)
    normal = old._normal_identity(learner, b)
    balanced_result, balanced_shards = _balanced_gate(learner, output, normal)
    if balanced_result["all_passed"]:
        timing_result = _timing_gate(learner, output, balanced_shards)
    else:
        timing_result = {
            "not_run": True,
            "reason": "balanced frozen gate failed",
            "all_passed": False,
        }
    frozen_hashes = {
        "B_unchanged": _sha256(b_path) == b_hash,
        "causal_A_unchanged": _sha256(causal_path) == causal_hash,
        "delayed_checkpoint_unchanged": _sha256(TRAINED) == delayed_hash,
    }
    gates = {
        "balanced_gate_passed": bool(balanced_result["all_passed"]),
        "timing_gate_passed": bool(timing_result["all_passed"]),
        **frozen_hashes,
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "scope": SCOPE_NAME,
        "contract": str(CONTRACT.resolve()),
        "simulation_config": simulation_config,
        "network_updates": 0,
        "normal_gaze_identity": normal,
        "balanced_gate": balanced_result,
        "timing_gate": timing_result,
        "frozen_hashes": frozen_hashes,
        "gates": gates,
        "all_passed": all(gates.values()),
        "stop_decision": (
            "eligible_to_prepare_complete_A_training"
            if all(gates.values())
            else "stop_before_complete_A_training"
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "balanced_routes": report["balanced_gate"]["participation_routes"],
                "low_source49": report["balanced_gate"]["low_source49_regression"],
                "balanced_gates": report["balanced_gate"]["gates"],
                "timing_gate": report["timing_gate"],
                "gates": report["gates"],
                "all_passed": report["all_passed"],
                "stop_decision": report["stop_decision"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
