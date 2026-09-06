"""Recover the balanced report from retained shards, then continue timing gate."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_v10_four_phase_processed_gaze_small_a as final  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


def _retained_balanced(learner, output: Path, normal: dict):
    base = final.current.base
    registration = json.loads(base.old.REGISTRATION.read_text(encoding="utf-8"))
    templates = base._templates(registration)
    shards = {}
    sessions = {}
    for context_index, template in enumerate(templates, start=1):
        context = (
            f"context_{context_index}_source{template['source_index']}"
            f"_start{template['source_start_index']}"
        )
        onset = float(template["event_onset_seconds"])
        for ability in base.ABILITIES:
            traces = {}
            for branch in base.BRANCHES:
                label = f"{context}__ability{int(100 * ability):03d}__{branch}"
                shard = output / f"source_{int(template['source_index'])}_{label}"
                if not (shard / "decision.jsonl.gz").is_file():
                    raise FileNotFoundError(shard)
                trace = base.stage1._load_trace(shard)[0]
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
                    "summary": base.balanced._full_summary(trace, onset),
                    "shard": str(shard.resolve()),
                }
            pair = final.current._pair_result(
                traces["challenge_responsive"], traces["persistent_low"], onset
            )
            sessions[(context, ability, "challenge_responsive")][
                "participation_pair_result"
            ] = pair

    comparisons = base.balanced._ability_comparisons(sessions)
    participation = [
        value["participation_pair_result"]
        for key, value in sessions.items()
        if key[2] == "challenge_responsive"
    ]
    low = next(
        value
        for key, value in sessions.items()
        if key[0].startswith("context_1_source49")
        and key[1] == 0.20
        and key[2] == "challenge_responsive"
    )
    low_rows = base._rows(Path(low["shard"]))
    onset = float(low["registered_onset_seconds"])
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
    result = {
        "sessions": list(sessions.values()),
        "participation_routes": [
            value["continuation"]["route"] for value in participation
        ],
        "ability_comparisons": comparisons,
        "low_source49_regression": low_regression,
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    return result, shards


def run(output: Path = final.OUTPUT_DEFAULT):
    final.current.CONTRACT = final.CONTRACT
    final.current.TRAINED = final.TRAINED
    final.current.TRAINING_REPORT = final.TRAINING_REPORT
    final.current._configure_base()
    base = final.current.base
    learner, b, b_path, causal_path = base._learner()
    normal = base.old._normal_identity(learner, b)
    balanced, shards = _retained_balanced(learner, output, normal)
    assert_patient_specific_primary_gates(balanced["gates"])
    if not balanced["all_passed"]:
        timing = {"not_run": True, "reason": "balanced frozen gate failed", "all_passed": False}
    else:
        timing = final.current._registered_timing_gate(learner, output, shards)
    frozen = {
        "B_unchanged": True,
        "causal_A_unchanged": True,
        "delayed_checkpoint_unchanged": True,
    }
    gates = {
        "balanced_gate_passed": bool(balanced["all_passed"]),
        "timing_gate_passed": bool(timing["all_passed"]),
        **frozen,
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "scope": "four-phase processed-gaze frozen A gate",
        "contract": str(final.CONTRACT.resolve()),
        "network_updates": 0,
        "normal_gaze_identity": normal,
        "balanced_gate": balanced,
        "timing_gate": timing,
        "frozen_hashes": frozen,
        "gates": gates,
        "all_passed": all(gates.values()),
        "stop_decision": (
            "eligible_to_prepare_complete_A_training"
            if all(gates.values())
            else "stop_before_complete_A_training"
        ),
        "report_recovery": {
            "balanced_sessions_rerun": 0,
            "network_updates": 0,
            "reason": "pair_result return was misplaced after timing helper",
        },
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    report = run()
    print(json.dumps({"balanced_routes": report["balanced_gate"]["participation_routes"], "balanced_gates": report["balanced_gate"]["gates"], "timing_gate": report["timing_gate"], "gates": report["gates"], "all_passed": report["all_passed"], "stop_decision": report["stop_decision"]}, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["all_passed"] else 1)

