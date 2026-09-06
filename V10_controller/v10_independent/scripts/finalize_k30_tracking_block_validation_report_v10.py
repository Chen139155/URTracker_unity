"""Recompute the approved report gates without rerunning the completed job."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_tracking_block_closed_loop_validation_v10 as validation  # noqa: E402


def main() -> int:
    existing = json.loads(validation.REPORT.read_text(encoding="utf-8"))
    original = validation.base.run
    validation.base.run = lambda *args, **kwargs: existing
    try:
        report = validation.run()
    finally:
        validation.base.run = original
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_gates": [
                    name
                    for name, value in report["primary_gates"].items()
                    if not value
                ],
                "branch_summary": report["validation_branch_summary"],
                "report": str(validation.REPORT),
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
