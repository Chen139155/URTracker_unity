"""Add mandatory metadata to the completed engineering A without retraining."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_v10_10hz_engineering_small_a import (  # noqa: E402
    finalize_checkpoint_metadata,
)


OUTPUT = ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_A_20260814"
CHECKPOINT = OUTPUT / "engineering_small_A_10hz.checkpoint.pt"
REPORT = OUTPUT / "training_report.json"


def main() -> int:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    digest = finalize_checkpoint_metadata(CHECKPOINT)
    report["checkpoint_sha256"] = digest
    report["checkpoint_metadata_repaired_without_retraining"] = True
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"checkpoint": str(CHECKPOINT.resolve()), "sha256": digest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
