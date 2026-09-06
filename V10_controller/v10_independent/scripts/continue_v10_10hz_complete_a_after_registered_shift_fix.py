"""Repair the registered shifted-gaze control and continue complete A evaluation.

The first formal quick gate delayed every gaze observation in the session.
Source 49 contains an earlier gaze event, so correct and shifted trajectories
had already diverged before the registered 11.2 s event.  This continuation
keeps all pre-registration learner inputs unchanged and delays only the gaze
column at and after each registered onset.  Training, checkpoints, correct-A
traces, current-B traces and balanced ability/participation traces are reused.
"""

from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_10hz_complete_a_on_frozen_b as formal  # noqa: E402


OUTPUT = formal.OUTPUT_DEFAULT
QUICK = OUTPUT / "quick_gate"
REPORT = QUICK / "report.json"
STALE = QUICK / "report_stale_global_session_delay.json"
SHIFT_DECISIONS = 5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RegisteredOnsetGazeDelay:
    """Delay only gaze samples at/after one registered learner-time onset."""

    def __init__(
        self,
        learner: Any,
        *,
        registered_onset_seconds: float,
        decision_seconds: float,
        delay_decisions: int,
    ) -> None:
        self.learner = learner
        self.onset_decision = int(
            round(float(registered_onset_seconds) / float(decision_seconds))
        )
        self.delay_decisions = int(delay_decisions)
        self.decision_index = 0
        self.audit: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.learner, name)

    def decide(
        self,
        observations: np.ndarray,
        previous_actions: np.ndarray,
        valid: np.ndarray,
        **kwargs: Any,
    ) -> Any:
        original = np.asarray(observations, dtype=np.float64)
        modified = original.copy()
        valid_mask = np.asarray(valid, dtype=bool)
        slots = np.flatnonzero(valid_mask)
        global_indices = np.arange(
            self.decision_index - len(slots) + 1,
            self.decision_index + 1,
            dtype=int,
        )
        global_to_slot = {
            int(global_index): int(slot)
            for global_index, slot in zip(global_indices, slots, strict=True)
        }
        changed_slots = []
        for global_index, slot in zip(global_indices, slots, strict=True):
            if global_index < self.onset_decision:
                continue
            source_global = max(0, int(global_index) - self.delay_decisions)
            if source_global not in global_to_slot:
                source_global = int(global_indices[0])
            source_slot = global_to_slot[source_global]
            modified[slot, 0] = original[source_slot, 0]
            if not np.isclose(
                modified[slot, 0], original[slot, 0], atol=0.0, rtol=0.0
            ):
                changed_slots.append(int(slot))
        pre_onset = global_indices < self.onset_decision
        pre_difference = 0.0
        if np.any(pre_onset):
            pre_slots = slots[pre_onset]
            pre_difference = float(
                np.max(np.abs(modified[pre_slots, 0] - original[pre_slots, 0]))
            )
        mechanical_difference = float(
            np.max(np.abs(modified[:, 1:] - original[:, 1:]))
        )
        self.audit.append(
            {
                "decision_index": self.decision_index,
                "registered_onset_decision": self.onset_decision,
                "valid_history_count": int(len(slots)),
                "changed_gaze_history_slots": changed_slots,
                "latest_original_gaze": float(original[slots[-1], 0]),
                "latest_delayed_gaze": float(modified[slots[-1], 0]),
                "maximum_pre_onset_gaze_difference": pre_difference,
                "maximum_mechanical_input_difference": mechanical_difference,
            }
        )
        self.decision_index += 1
        return self.learner.decide(
            modified,
            previous_actions,
            valid,
            **kwargs,
        )


def _run_selective_shift(
    learner: Any,
    event: dict[str, Any],
    output: Path,
) -> tuple[Path, dict[str, Any]]:
    source = int(event["source_index"])
    event_id = str(event["event_id"])
    label = f"{event_id}__timing_shifted_registered_only"
    shard = output / f"source_{source}_{label}"
    if shard.exists():
        raise FileExistsError(shard)
    wrapped = RegisteredOnsetGazeDelay(
        learner,
        registered_onset_seconds=float(event["event_onset_seconds"]),
        decision_seconds=formal.common.TIMING.decision_seconds,
        delay_decisions=SHIFT_DECISIONS,
    )
    scenario = replace(
        formal.gaze_gate.base.stage1._evaluation_scenario(event),
        response_branch="challenge_responsive",
    )
    seed = formal.legacy72._seed(
        formal.legacy72.TEST_SEED,
        source,
        10,
        2,
    )
    result = formal.gaze_gate.base.stage1._evaluate_one(
        label=label,
        learner=wrapped,
        config=formal.legacy72.approved_simulation_config("A"),
        scenario=scenario,
        source=source,
        seed=seed,
        output=output,
        gaze_delay=0,
    )
    audit = {
        "scope": "registered-onset-only shifted learner gaze",
        "event_id": event_id,
        "registered_onset_seconds": float(event["event_onset_seconds"]),
        "registered_onset_decision": wrapped.onset_decision,
        "delay_decisions": SHIFT_DECISIONS,
        "delay_seconds": SHIFT_DECISIONS
        * formal.common.TIMING.decision_seconds,
        "environment_gaze_unchanged": True,
        "mechanical_learner_inputs_unchanged": all(
            row["maximum_mechanical_input_difference"] == 0.0
            for row in wrapped.audit
        ),
        "all_pre_onset_gaze_history_unchanged": all(
            row["maximum_pre_onset_gaze_difference"] == 0.0
            for row in wrapped.audit
        ),
        "first_decision_with_changed_gaze_input": next(
            (
                row["decision_index"]
                for row in wrapped.audit
                if row["changed_gaze_history_slots"]
            ),
            None,
        ),
        "decision_count": len(wrapped.audit),
        "decisions": wrapped.audit,
    }
    formal._write_json(result / "registered_shift_audit.json", audit)
    return result, audit


def _repair_quick_gate(learner: Any) -> dict[str, Any]:
    if not REPORT.is_file():
        raise FileNotFoundError(REPORT)
    if STALE.exists():
        raise FileExistsError(STALE)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    stale = copy.deepcopy(report)
    registration = json.loads(
        formal.gaze_gate.base.old.REGISTRATION.read_text(encoding="utf-8")
    )
    previous_events = {
        str(row["event_id"]): row for row in report["timing_gate"]["events"]
    }
    rows = []
    for event in registration["events"]:
        event_id = str(event["event_id"])
        previous = previous_events[event_id]
        correct_shard = Path(previous["correct_shard"])
        current_b_shard = Path(previous["current_B_shard"])
        shifted_shard, audit = _run_selective_shift(learner, event, QUICK)
        correct = formal.gaze_gate.base.stage1._load_trace(correct_shard)[0]
        shifted = formal.gaze_gate.base.stage1._load_trace(shifted_shard)[0]
        frozen_b = formal.gaze_gate.base.stage1._load_trace(current_b_shard)[0]
        raw = formal.gaze_gate._registered_immediate_reduction(
            correct,
            shifted,
            frozen_b,
            float(event["event_onset_seconds"]),
        )
        benefit = formal.gaze_gate._benefit_adjudication(event)
        result = raw
        if not benefit["benefit_eligible"]:
            result = {
                "eligible": False,
                "passed": None,
                "ineligibility_reason": benefit["reason"],
                "registered_onset_seconds": float(event["event_onset_seconds"]),
                "raw_action_response": raw,
            }
        rows.append(
            {
                "event_id": event_id,
                "ability": float(event["ability"]),
                "correct_shard": str(correct_shard.resolve()),
                "shifted_shard": str(shifted_shard.resolve()),
                "current_B_shard": str(current_b_shard.resolve()),
                "selective_shift_audit": {
                    key: value for key, value in audit.items() if key != "decisions"
                },
                "benefit_adjudication": benefit,
                "registered_immediate_reduction": result,
            }
        )
    eligible = [
        row for row in rows if row["registered_immediate_reduction"]["eligible"]
    ]
    no_benefit = [
        row for row in rows if not row["benefit_adjudication"]["benefit_eligible"]
    ]
    timing_gates = {
        "exact_four_registered_medium_high_events": len(rows) == 4,
        "registered_shift_preserves_every_pre_onset_context": all(
            row["selective_shift_audit"][
                "all_pre_onset_gaze_history_unchanged"
            ]
            and row["selective_shift_audit"][
                "mechanical_learner_inputs_unchanged"
            ]
            and float(
                row["registered_immediate_reduction"].get(
                    "prior_correct_shifted_action_max_difference",
                    row["registered_immediate_reduction"]
                    .get("raw_action_response", {})
                    .get("prior_correct_shifted_action_max_difference", math.inf),
                )
            )
            <= 1e-10
            and float(
                row["registered_immediate_reduction"].get(
                    "prior_correct_shifted_mechanical_max_difference",
                    row["registered_immediate_reduction"]
                    .get("raw_action_response", {})
                    .get("prior_correct_shifted_mechanical_max_difference", math.inf),
                )
            )
            <= 1e-10
            for row in rows
        ),
        "current_B_comparator_uses_approved_configuration": bool(
            report["timing_gate"]["current_B_simulation_config"]["all_passed"]
        ),
        "benefit_eligible_events_present": bool(eligible),
        "known_no_benefit_events_excluded_from_required_action_scoring": len(
            no_benefit
        )
        == 2,
        "actual_correct_gaze_reduces_before_registered_shift_and_B_on_every_eligible_event": bool(
            eligible
        )
        and all(
            row["registered_immediate_reduction"]["passed"] for row in eligible
        ),
    }
    formal.assert_patient_specific_primary_gates(timing_gates)
    report["timing_gate"].update(
        {
            "intervention": (
                "delay only learner gaze samples at/after each registered onset; "
                "preserve all earlier gaze and every mechanical input"
            ),
            "eligible_event_count": len(eligible),
            "ineligible_event_count": len(rows) - len(eligible),
            "no_benefit_event_count": len(no_benefit),
            "eligible_abilities": sorted(
                {float(row["ability"]) for row in eligible}
            ),
            "events": rows,
            "gates": timing_gates,
            "all_passed": all(timing_gates.values()),
        }
    )
    report["gates"]["timing_gate_passed"] = all(timing_gates.values())
    report["all_passed"] = all(report["gates"].values())
    report["stop_decision"] = (
        "complete_A_quick_gate_passed"
        if report["all_passed"]
        else "stop_complete_A_registered_timing_gate_failed"
    )
    report["registered_shift_fix"] = {
        "continuation_runner": str(Path(__file__).resolve()),
        "continuation_runner_sha256": _sha256(Path(__file__).resolve()),
        "network_updates": 0,
        "reused_balanced_sessions": 12,
        "reused_correct_A_sessions": 4,
        "reused_current_B_sessions": 4,
        "new_selective_shift_sessions": 4,
        "reason": (
            "the stale negative control delayed earlier same-session gaze events "
            "and was already mechanically/action divergent before the registered onset"
        ),
        "stale_report": str(STALE.resolve()),
    }
    shutil.copy2(REPORT, STALE)
    formal._write_json(REPORT, report)
    return report


def main() -> int:
    training_report = OUTPUT / "training_report.json"
    training = json.loads(training_report.read_text(encoding="utf-8"))
    learner, _, _, _ = formal._load_final_learners(
        Path(training["checkpoint"]), training_report
    )
    repaired = _repair_quick_gate(learner)
    if not repaired["all_passed"]:
        print(
            json.dumps(
                {
                    "status": "registered_shift_gate_failed",
                    "timing_gates": repaired["timing_gate"]["gates"],
                    "all_passed": False,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 1

    original_quick_run = formal.gaze_gate.base.run
    formal.gaze_gate.base.run = lambda _: repaired
    try:
        report = formal.run(OUTPUT, stage="evaluate")
    finally:
        formal.gaze_gate.base.run = original_quick_run
    print(
        json.dumps(
            {
                "status": report["status"],
                "gates": report.get("gates"),
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
