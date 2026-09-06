"""Frozen 3-ability x 2-participation x 2-context gate for current small A."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10_gaze_outcome_conditioned_small_gate as outcome  # noqa: E402
import evaluate_v10_10hz_matched_exploration_small_a as old  # noqa: E402
import evaluate_v10_10hz_paired_gaze_causal_small_a as current  # noqa: E402
import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = (
    ROOT
    / "docs"
    / "V10_GAZE_BALANCED_ABILITY_PARTICIPATION_FROZEN_GATE_CONTRACT.md"
)
OUTPUT_DEFAULT = (
    ROOT / "reports" / "GAZE_BALANCED_ABILITY_PARTICIPATION_FROZEN_20260814"
)
ABILITIES = (0.20, 0.50, 0.80)
BRANCHES = ("challenge_responsive", "persistent_low")
GRID_STEP = 0.025
WINDOW_SECONDS = 4.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _templates(registration: dict[str, Any]) -> list[dict[str, Any]]:
    by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for event in registration["events"]:
        key = (int(event["source_index"]), int(event["source_start_index"]))
        by_key.setdefault(key, event)
    required = ((49, 4956), (60, 1097))
    missing = [key for key in required if key not in by_key]
    if missing:
        raise RuntimeError(f"registered matched contexts missing: {missing}")
    return [copy.deepcopy(by_key[key]) for key in required]


def _full_summary(rows: list[dict[str, Any]], onset: float) -> dict[str, Any]:
    post = outcome._summary(rows, onset, min(25.0, onset + WINDOW_SECONDS))
    therapy = [row for row in rows if row["mode"] == "therapy"]
    recovery = [row for row in rows if row["mode"] != "therapy"]
    post.update(
        {
            "therapy_decision_count": len(therapy),
            "recovery_or_confirmation_decision_count": len(recovery),
            "whole_session_mean_requested_delta_k": float(
                np.mean([row["requested_delta_k"] for row in rows])
            ),
            "whole_session_tracking_override_fraction": float(
                np.mean(
                    [
                        "tracking_override" in str(row["selection_mode"])
                        for row in rows
                    ]
                )
            ),
            "whole_session_qualified_fraction": float(
                np.mean(
                    [row["block_median_tracking_error_m"] <= 0.020 for row in rows]
                )
            ),
        }
    )
    return post


def _equal_before_response(
    responsive: list[dict[str, Any]],
    persistent: list[dict[str, Any]],
    response_time: float | None,
) -> bool:
    for left, right in zip(responsive, persistent, strict=True):
        if response_time is not None and float(left["end_time_seconds"]) >= response_time:
            break
        if not np.isclose(
            left["requested_delta_k"], right["requested_delta_k"], atol=1e-10, rtol=0.0
        ):
            return False
        if not np.allclose(
            np.asarray(left["start_observation"], dtype=float),
            np.asarray(right["start_observation"], dtype=float),
            atol=1e-10,
            rtol=0.0,
        ):
            return False
    return True


def _participation_result(
    responsive: list[dict[str, Any]],
    persistent: list[dict[str, Any]],
    onset: float,
) -> dict[str, Any]:
    response_time = outcome._response_time(responsive)
    equal_before = _equal_before_response(responsive, persistent, response_time)
    if response_time is not None:
        continuation = outcome._post_response_outcome(
            responsive, persistent, response_time
        )
    else:
        left = outcome._summary(
            responsive, onset, min(25.0, onset + WINDOW_SECONDS)
        )
        right = outcome._summary(
            persistent, onset, min(25.0, onset + WINDOW_SECONDS)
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
        route = (
            "same_low_action_admissible"
            if both_floor_qualified
            else "task_priority_interruption"
            if task_priority
            else "unresolved_no_response"
        )
        continuation = {
            "route": route,
            "responsive": left,
            "persistent": right,
            "passed": bool(both_floor_qualified or task_priority),
        }
    consequence_dependent = continuation["route"] in {
        "measured_nonresponse_restoration",
    }
    return {
        "response_time_seconds": response_time,
        "paths_equal_before_response": equal_before,
        "continuation": continuation,
        "consequence_dependent_continuation": consequence_dependent,
        "passed": bool(equal_before and continuation["passed"]),
    }


def _need(summary: dict[str, Any]) -> tuple[float, float]:
    return (
        1.0 - float(summary["whole_session_qualified_fraction"]),
        float(summary["whole_session_tracking_override_fraction"]),
    )


def _ability_comparisons(
    sessions: dict[tuple[str, float, str], dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for context in sorted({key[0] for key in sessions}):
        for branch in BRANCHES:
            for lower, higher in ((0.20, 0.50), (0.50, 0.80), (0.20, 0.80)):
                left = sessions[(context, lower, branch)]["summary"]
                right = sessions[(context, higher, branch)]["summary"]
                left_need = _need(left)
                right_need = _need(right)
                greater_need = left_need > right_need
                action_delta = float(
                    left["whole_session_mean_requested_delta_k"]
                    - right["whole_session_mean_requested_delta_k"]
                )
                consistent = bool(not greater_need or action_delta >= -GRID_STEP - 1e-12)
                demonstrated = bool(greater_need and action_delta >= GRID_STEP - 1e-12)
                rows.append(
                    {
                        "context": context,
                        "branch": branch,
                        "lower_ability": lower,
                        "higher_ability": higher,
                        "lower_need": left_need,
                        "higher_need": right_need,
                        "lower_minus_higher_mean_delta_k": action_delta,
                        "greater_measured_need": greater_need,
                        "need_conditioned_assistance_consistent": consistent,
                        "need_conditioned_extra_assistance_demonstrated": demonstrated,
                    }
                )
    return rows


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not CONTRACT.is_file():
        raise FileNotFoundError(CONTRACT)
    registration = json.loads(old.REGISTRATION.read_text(encoding="utf-8"))
    templates = _templates(registration)
    a, b, b_path = current._learners()
    normal = old._normal_identity(a, b)
    trained_hash_before = _sha256(current.TRAINED)
    b_hash_before = _sha256(b_path)
    output.mkdir(parents=True)
    sessions: dict[tuple[str, float, str], dict[str, Any]] = {}
    for context_index, template in enumerate(templates, start=1):
        context = f"context_{context_index}_source{template['source_index']}_start{template['source_start_index']}"
        onset = float(template["event_onset_seconds"])
        for ability in ABILITIES:
            traces: dict[str, list[dict[str, Any]]] = {}
            for branch in BRANCHES:
                event = copy.deepcopy(template)
                event["ability"] = ability
                event["response_branch"] = branch
                label = f"{context}__ability{int(100 * ability):03d}__{branch}"
                shard = old._run(
                    a,
                    event,
                    output,
                    branch=branch,
                    delay=0,
                    label=label,
                )
                trace = stage1._load_trace(shard)[0]
                traces[branch] = trace
                sessions[(context, ability, branch)] = {
                    "context": context,
                    "ability": ability,
                    "branch": branch,
                    "source_index": int(template["source_index"]),
                    "source_start_index": int(template["source_start_index"]),
                    "registered_onset_seconds": onset,
                    "decision_count": len(trace),
                    "summary": _full_summary(trace, onset),
                    "shard": str(shard.resolve()),
                }
            pair = _participation_result(
                traces["challenge_responsive"], traces["persistent_low"], onset
            )
            sessions[(context, ability, "challenge_responsive")][
                "participation_pair_result"
            ] = pair

    comparisons = _ability_comparisons(sessions)
    participation = [
        value["participation_pair_result"]
        for key, value in sessions.items()
        if key[2] == "challenge_responsive"
    ]
    gates = {
        "normal_gaze_A_exactly_matches_frozen_B": bool(normal["passed"]),
        "exactly_twelve_equal_count_frozen_sessions": len(sessions) == 12,
        "all_sessions_have_complete_decision_traces": all(
            value["decision_count"] == 250 for value in sessions.values()
        ),
        "all_participation_pairs_equal_before_measured_response": all(
            value["paths_equal_before_response"] for value in participation
        ),
        "all_participation_pairs_have_task_consistent_continuation": all(
            value["passed"] for value in participation
        ),
        "participation_consequence_changes_continuation_in_at_least_one_pair": any(
            value["consequence_dependent_continuation"] for value in participation
        ),
        "no_need_conditioned_ability_inversion": all(
            value["need_conditioned_assistance_consistent"] for value in comparisons
        ),
        "ability_extra_assistance_demonstrated_when_need_is_greater": any(
            value["need_conditioned_extra_assistance_demonstrated"]
            for value in comparisons
        ),
        "A_checkpoint_unchanged": _sha256(current.TRAINED) == trained_hash_before,
        "B_checkpoint_unchanged": _sha256(b_path) == b_hash_before,
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "scope": "frozen equal-count ability and participation audit of current small A",
        "contract": str(CONTRACT.resolve()),
        "network_updates": 0,
        "B_modified_retrained_or_rerun": False,
        "normal_gaze_identity": normal,
        "sessions": list(sessions.values()),
        "ability_comparisons": comparisons,
        "participation_routes": [
            value["continuation"]["route"] for value in participation
        ],
        "gates": gates,
        "all_passed": all(gates.values()),
        "stop_decision": (
            "eligible_to_prepare_complete_A_training"
            if all(gates.values())
            else "stop_before_complete_A_training"
        ),
        "source_hashes": {
            "A_checkpoint": trained_hash_before,
            "B_checkpoint": b_hash_before,
            "registration": _sha256(old.REGISTRATION),
        },
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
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
                "session_count": len(report["sessions"]),
                "participation_routes": report["participation_routes"],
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
