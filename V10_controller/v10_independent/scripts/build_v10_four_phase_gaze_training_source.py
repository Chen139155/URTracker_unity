"""Join retained 0/pi and new pi/2/3pi/2 reports without copying traces."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = (
    ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_GAZE_RESPONSE_20260814"
)
SUPPLEMENT = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_FOUR_PHASE_SUPPLEMENT_20260814"
OUTPUT = (
    ROOT
    / "reports"
    / "V10_10HZ_CONFIG_CORRECTED_FOUR_PHASE_SOURCE_20260814"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(output: Path = OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError(output)
    original_path = ORIGINAL / "report.json"
    supplement_path = SUPPLEMENT / "report.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    supplement = json.loads(supplement_path.read_text(encoding="utf-8"))
    sessions = [*original["sessions"], *supplement["sessions"]]
    phase_counts = Counter(
        round(float(row["spec"]["context"]["phase"]), 12) for row in sessions
    )
    source_counts = Counter(
        int(row["spec"]["context"]["source"]) for row in sessions
    )
    declared_phases = {
        round(value, 12) for value in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
    }
    original_integrity = {
        key: bool(value)
        for key, value in original["gates"].items()
        if key != "at_least_eight_qualified_gaze_sessions_each_cell"
    }
    combined_qualified = {
        cell: int(original["cell_coverage"][cell]["qualified_actionable_sessions"])
        + int(supplement["cell_coverage"][cell]["qualified_actionable_sessions"])
        for cell in original["cell_coverage"]
    }
    gates = {
        "original_integrity_gates_passed": all(original_integrity.values()),
        "supplement_collection_passed": bool(supplement["all_passed"]),
        "combined_qualified_gaze_coverage_every_cell": all(
            value >= 8 for value in combined_qualified.values()
        ),
        "exact_288_complete_sessions": len(sessions) == 288,
        "four_phases_with_72_sessions_each": (
            set(phase_counts) == declared_phases
            and set(phase_counts.values()) == {72}
        ),
        "regression_sources_49_and_60_absent": not bool(
            {49, 60}.intersection(source_counts)
        ),
        "only_training_pool_gaze_sources_7_and_23": set(source_counts) == {7, 23},
        "all_shards_present": all(
            (Path(row["shard"]) / "decision.jsonl.gz").is_file()
            for row in sessions
        ),
    }
    report = {
        "scope": "four-phase matched gaze delayed-feasibility training source",
        "project": "V10",
        "contract": str(
            (
                ROOT
                / "docs"
                / "V10_FOUR_PHASE_GAZE_HOLD_PREEMPTION_CONTRACT.md"
            ).resolve()
        ),
        "source_reports": [
            {"path": str(original_path.resolve()), "sha256": _sha256(original_path)},
            {
                "path": str(supplement_path.resolve()),
                "sha256": _sha256(supplement_path),
            },
        ],
        "phase_counts": {str(key): value for key, value in phase_counts.items()},
        "gaze_source_counts": {
            str(key): value for key, value in source_counts.items()
        },
        "combined_qualified_actionable_sessions_by_cell": combined_qualified,
        "sessions": sessions,
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({"gates": result["gates"], "all_passed": result["all_passed"]}, indent=2))
    raise SystemExit(0 if result["all_passed"] else 1)
