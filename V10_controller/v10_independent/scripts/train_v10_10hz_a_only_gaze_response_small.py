"""Train only A on the expanded matched natural gaze-response data."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_10hz_matched_exploration_small_a as base  # noqa: E402


SOURCE = ROOT / "reports" / "E15_V10_10HZ_A_ONLY_GAZE_RESPONSE_COLLECTION_20260813"
PER_CELL = 16
PASSES = 8
TRANSITIONS_PER_CELL = 24 * 246
UPDATES = PASSES * (TRANSITIONS_PER_CELL // PER_CELL)
APPROVED_EXCEPTION = "at_least_eight_qualified_gaze_sessions_each_cell"


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coverage = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    for name, value in coverage["cell_coverage"].items():
        ability = float(name.split("|", 1)[0].split("=", 1)[1])
        required = 6 if ability == 0.2 else 8
        observed = int(value["qualified_actionable_sessions"])
        if observed < required:
            raise RuntimeError(
                f"approved qualified gaze coverage failed for {name}: "
                f"observed={observed}, required={required}"
            )
    base.SOURCE = SOURCE
    base.PER_CELL = PER_CELL
    base.UPDATES = UPDATES
    base.APPROVED_COVERAGE_EXCEPTIONS = (APPROVED_EXCEPTION,)
    base.CHECKPOINT_CONDITION = "A_single_processed_gaze_input_expanded_natural_response"
    report = base.run(args.output.resolve())
    report["scope"] = "small A-only gaze response on expanded matched natural interactions"
    report["training_passes"] = PASSES
    report["expected_exact_exposure_per_transition"] = PASSES
    report["approved_qualified_gaze_coverage"] = {
        "low_ability_per_branch": 6,
        "medium_high_ability_per_branch": 8,
        "observed": {
            name: int(value["qualified_actionable_sessions"])
            for name, value in coverage["cell_coverage"].items()
        },
    }
    report["all_passed"] = bool(
        report["all_passed"]
        and report["sampling"]["minimum_exposure"] == PASSES
        and report["sampling"]["maximum_exposure"] == PASSES
    )
    (args.output.resolve() / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "updates": report["updates"],
                "sampling": report["sampling"],
                "preservation": report["copied_B_tensor_preservation"],
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
