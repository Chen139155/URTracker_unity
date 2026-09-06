"""Run the retained quick gates against the engineering-only small A."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_v10_processed_gaze_delayed_feasibility_small_a as current  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_10HZ_ENGINEERING_SMALL_A_CONTRACT.md"
TRAINED = (
    ROOT
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_A_20260814"
    / "engineering_small_A_10hz.checkpoint.pt"
)
TRAINING_REPORT = TRAINED.parent / "training_report.json"
OUTPUT_DEFAULT = (
    ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_A_GATE_20260814"
)


def run(output: Path) -> dict:
    current.CONTRACT = CONTRACT
    current.TRAINED = TRAINED
    current.TRAINING_REPORT = TRAINING_REPORT
    current._configure_base()
    current.base.SCOPE_NAME = "engineering-only small A frozen gate"
    return current.base.run(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "balanced_routes": report["balanced_gate"][
                    "participation_routes"
                ],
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
