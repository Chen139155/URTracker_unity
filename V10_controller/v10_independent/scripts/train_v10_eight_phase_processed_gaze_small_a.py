"""Train the processed-gaze delayed twins on all eight declared phases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_gaze_delayed_feasibility_small_a as base  # noqa: E402
from v10_candidates.processed_delayed_feasible_gaze_task_first_sac import DeviceProcessedDelayedFeasibleGazeTaskFirstSAC  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_EIGHT_PHASE_GAZE_DELAYED_FEASIBILITY_CONTRACT.md"
SOURCE = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_EIGHT_PHASE_SOURCE_20260814"
OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_EIGHT_PHASE_SMALL_A_20260814"


def run(output: Path) -> dict:
    base.CONTRACT = CONTRACT
    base.SOURCE = SOURCE
    base.CURRENT_A = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_GAZE_CAUSAL_A_20260814" / "paired_gaze_causal_small_a.checkpoint.pt"
    base.CURRENT_A_REPORT = base.CURRENT_A.parent / "training_report.json"
    base.DeviceDelayedFeasibleGazeTaskFirstSAC = DeviceProcessedDelayedFeasibleGazeTaskFirstSAC
    base.EXPECTED_SESSIONS = 576
    base.EXPECTED_TRANSITIONS = 120_960
    base.EXPECTED_PER_CELL = 20_160
    base.CHECKPOINT_FILENAME = "eight_phase_processed_gaze_small_a.checkpoint.pt"
    base.CONDITION_NAME = "A_eight_phase_processed_gaze_delayed_feasible"
    base.SCOPE_NAME = "eight-phase processed-gaze delayed-feasibility small training"
    return base.run(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(json.dumps({"training": report["training"], "training_gates": report["training_gates"], "all_passed": report["all_passed"], "checkpoint": report["checkpoint"]}, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
