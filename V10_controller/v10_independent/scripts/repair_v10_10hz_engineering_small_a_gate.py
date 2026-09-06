"""Repair the engineering A report with frozen event-benefit adjudication.

No simulation, learning or checkpoint write is performed.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_v10_processed_gaze_delayed_feasibility_small_a as evaluator  # noqa: E402


REPORT = (
    ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_A_GATE_20260814" / "report.json"
)
ORIGINAL = REPORT.with_name("report_stale_all_events_gate.json")


def main() -> int:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if ORIGINAL.exists():
        raise FileExistsError(ORIGINAL)
    original = copy.deepcopy(report)
    events = report["timing_gate"]["events"]
    for row in events:
        event = {
            "source_index": int(row["event_id"].split("source", 1)[1].split("_", 1)[0]),
            "source_start_index": int(row["event_id"].split("start", 1)[1].split("_", 1)[0]),
            "ability": float(row["ability"]),
        }
        adjudication = evaluator._benefit_adjudication(event)
        row["benefit_adjudication"] = adjudication
        if not adjudication["benefit_eligible"]:
            raw = row["registered_immediate_reduction"]
            row["registered_immediate_reduction"] = {
                "eligible": False,
                "passed": None,
                "ineligibility_reason": adjudication["reason"],
                "registered_onset_seconds": raw["registered_onset_seconds"],
                "raw_action_response": raw,
            }
    eligible = [
        row
        for row in events
        if row["registered_immediate_reduction"]["eligible"]
    ]
    no_benefit = [
        row for row in events if not row["benefit_adjudication"]["benefit_eligible"]
    ]
    timing_gates = {
        "exact_four_registered_medium_high_events": len(events) == 4,
        "current_B_comparator_uses_approved_configuration": bool(
            report["timing_gate"]["current_B_simulation_config"]["all_passed"]
        ),
        "benefit_eligible_events_present": bool(eligible),
        "known_no_benefit_events_excluded_from_required_action_scoring": (
            len(no_benefit) == 2
        ),
        "actual_correct_gaze_reduces_before_shifted_and_B_on_every_eligible_event": bool(
            eligible
        )
        and all(row["registered_immediate_reduction"]["passed"] for row in eligible),
    }
    timing = report["timing_gate"]
    timing["eligible_event_count"] = len(eligible)
    timing["ineligible_event_count"] = len(events) - len(eligible)
    timing["no_benefit_event_count"] = len(no_benefit)
    timing["eligible_abilities"] = sorted({float(row["ability"]) for row in eligible})
    timing["gates"] = timing_gates
    timing["all_passed"] = all(timing_gates.values())
    report["gates"]["timing_gate_passed"] = timing["all_passed"]
    report["all_passed"] = all(report["gates"].values())
    report["stop_decision"] = (
        "engineering_small_A_ready_for_bridge"
        if report["all_passed"]
        else "stop_before_engineering_A_bridge"
    )
    report["report_repair"] = {
        "network_updates": 0,
        "simulation_sessions_rerun": 0,
        "reason": "replace_superseded_all-events-action gate with frozen benefit eligibility",
        "original_report": str(ORIGINAL.resolve()),
    }
    ORIGINAL.write_text(
        json.dumps(original, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"timing_gates": timing_gates, "all_passed": report["all_passed"], "stop_decision": report["stop_decision"]}, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
