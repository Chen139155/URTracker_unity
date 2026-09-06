"""Finalize the Stage-0 report from an already persisted 10 Hz smoke trace."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from v10_policy.outer_timing import OUTER_10HZ_HISTORY_4S_OUTCOME_0P5S as TIMING


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    episode = output / "episode"
    with gzip.open(episode / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        decisions = [json.loads(line) for line in stream]
    with gzip.open(episode / "physical.jsonl.gz", "rt", encoding="utf-8") as stream:
        physical_count = sum(1 for _ in stream)
    with (episode / "episodes.csv").open(newline="", encoding="utf-8") as stream:
        episodes = list(csv.DictReader(stream))
    eligible = [row for row in decisions if row["tracking_target_replay_eligible"]]
    margins = np.asarray(
        [row["tracking_target_signed_margin"] for row in eligible], dtype=float
    )
    gates = {
        "exact_250_decisions": [row["decision_index"] for row in decisions]
        == list(range(TIMING.episode_decisions)),
        "exact_1250_physical_samples": physical_count
        == TIMING.physical_samples_per_episode,
        "exact_246_replay_transitions": len(eligible) == TIMING.replay_decisions,
        "all_tracking_targets_finite": bool(np.isfinite(margins).all()),
        "each_target_records_four_following_actions": all(
            len(row["tracking_target_following_decision_indices"])
            == TIMING.evidence_decisions - 1
            and len(row["tracking_target_following_requested_actions"])
            == TIMING.evidence_decisions - 1
            for row in eligible
        ),
        "last_four_decisions_are_trace_only": all(
            not row["tracking_target_replay_eligible"]
            for row in decisions[-(TIMING.evidence_decisions - 1) :]
        ),
        "decision_time_fields_match_10hz": all(
            np.isclose(
                row["start_time_seconds"],
                row["decision_index"] * TIMING.decision_seconds,
                atol=1e-12,
                rtol=0.0,
            )
            and np.isclose(
                row["end_time_seconds"],
                (row["decision_index"] + 1) * TIMING.decision_seconds,
                atol=1e-12,
                rtol=0.0,
            )
            for row in decisions
        ),
        "one_complete_episode_summary": len(episodes) == 1,
    }
    report = {
        "scope": "10 Hz zero-update complete-episode smoke finalized from persisted artifacts",
        "timing": TIMING.manifest(),
        "learner_updates": 0,
        "decision_count": len(decisions),
        "physical_sample_count": physical_count,
        "replay_transition_count": len(eligible),
        "source_artifacts_reused_without_rerun": True,
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
