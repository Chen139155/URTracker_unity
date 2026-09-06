"""Collect equal outcome-blind interactions at all four diagonal phases."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import collect_v10_10hz_a_only_gaze_response as expanded  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_EIGHT_PHASE_GAZE_DELAYED_FEASIBILITY_CONTRACT.md"
OUTPUT_DEFAULT = ROOT / "reports" / "GAZE_DIAGONAL_PHASE_SUPPLEMENT_20260814"
EXPECTED_SESSIONS = 288
CONTEXTS = (
    {"context": 4, "source": 7, "start": 2480, "phase": math.pi / 4.0, "period": 8.0},
    {"context": 5, "source": 23, "start": 2405, "phase": 3.0 * math.pi / 4.0, "period": 8.0},
    {"context": 6, "source": 7, "start": 2480, "phase": 5.0 * math.pi / 4.0, "period": 8.0},
    {"context": 7, "source": 23, "start": 2405, "phase": 7.0 * math.pi / 4.0, "period": 8.0},
)


def _analyze(completed, before_hash):
    report = expanded._analyze(completed, before_hash)
    report["scope"] = "four-diagonal-phase matched gaze supplement"
    report["contract"] = str(CONTRACT.resolve())
    report["gates"].pop("exact_144_complete_finite_sessions", None)
    report["gates"]["exact_288_complete_finite_sessions"] = (
        len(report["sessions"]) == EXPECTED_SESSIONS
        and all(
            row["decision_count"] == expanded.common.TIMING.episode_decisions
            and row["episode"]["finite"]
            for row in report["sessions"]
        )
    )
    report["planned_training_exposure"] = {
        "sampler": "two exact equal-cell shuffled passes after eight-phase merge",
        "exposure_per_transition": 2,
        "role_weighting_or_duplication": False,
    }
    report["all_passed"] = all(report["gates"].values())
    return report


def run(output: Path, workers: int) -> dict:
    expanded.CONTRACT = CONTRACT
    expanded.base.CONTRACT = CONTRACT
    expanded.base.CONTEXTS = CONTEXTS
    expanded.base.SCHEDULES = expanded.SCHEDULES
    expanded.base._specs = expanded._specs
    expanded.base._analyze = _analyze
    specs = expanded._specs()
    if len(specs) != EXPECTED_SESSIONS:
        raise RuntimeError(f"expected {EXPECTED_SESSIONS} specs, got {len(specs)}")
    return expanded.base.run(output, workers)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    report = run(args.output.resolve(), args.workers)
    print(json.dumps({"sessions": len(report.get("sessions", [])), "responses": report.get("responsive_response_counts_by_ability"), "gates": report["gates"], "all_passed": report["all_passed"]}, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
