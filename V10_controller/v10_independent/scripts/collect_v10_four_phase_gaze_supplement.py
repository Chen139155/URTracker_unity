"""Collect equal outcome-blind interactions at pi/2 and 3pi/2."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import collect_v10_10hz_a_only_gaze_response as expanded  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_FOUR_PHASE_GAZE_HOLD_PREEMPTION_CONTRACT.md"
OUTPUT_DEFAULT = ROOT / "reports" / "GAZE_FOUR_PHASE_SUPPLEMENT_20260814"
CONTEXTS = (
    {
        "context": 2,
        "source": 7,
        "start": 2480,
        "phase": math.pi / 2.0,
        "period": 8.0,
    },
    {
        "context": 3,
        "source": 23,
        "start": 2405,
        "phase": 3.0 * math.pi / 2.0,
        "period": 8.0,
    },
)


def run(output: Path, workers: int) -> dict:
    expanded.CONTRACT = CONTRACT
    expanded.base.CONTRACT = CONTRACT
    expanded.base.CONTEXTS = CONTEXTS
    expanded.base.SCHEDULES = expanded.SCHEDULES
    expanded.base._specs = expanded._specs
    expanded.base._analyze = expanded._analyze
    return expanded.base.run(output, workers)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    report = run(args.output.resolve(), args.workers)
    print(
        json.dumps(
            {
                "sessions": len(report.get("sessions", [])),
                "responses": report.get("responsive_response_counts_by_ability"),
                "gates": report["gates"],
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

