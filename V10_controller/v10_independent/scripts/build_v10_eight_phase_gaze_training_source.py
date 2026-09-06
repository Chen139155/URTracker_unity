"""Join retained cardinal and new diagonal reports without copying traces."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CARDINAL = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_FOUR_PHASE_SOURCE_20260814"
DIAGONAL = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_DIAGONAL_PHASE_SUPPLEMENT_20260814"
OUTPUT = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_EIGHT_PHASE_SOURCE_20260814"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(output: Path = OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError(output)
    cardinal_path = CARDINAL / "report.json"
    diagonal_path = DIAGONAL / "report.json"
    cardinal = json.loads(cardinal_path.read_text(encoding="utf-8"))
    diagonal = json.loads(diagonal_path.read_text(encoding="utf-8"))
    sessions = [*cardinal["sessions"], *diagonal["sessions"]]
    phase_counts = Counter(round(float(row["spec"]["context"]["phase"]), 12) for row in sessions)
    source_counts = Counter(int(row["spec"]["context"]["source"]) for row in sessions)
    cell_counts = Counter(str(row["episode"]["cell_key"]) for row in sessions)
    declared_phases = {round(index * math.pi / 4.0, 12) for index in range(8)}
    gates = {
        "cardinal_source_passed": bool(cardinal["all_passed"]),
        "diagonal_supplement_passed": bool(diagonal["all_passed"]),
        "exact_576_complete_sessions": len(sessions) == 576,
        "eight_phases_with_72_sessions_each": set(phase_counts) == declared_phases and set(phase_counts.values()) == {72},
        "six_cells_with_96_sessions_each": len(cell_counts) == 6 and set(cell_counts.values()) == {96},
        "regression_sources_49_and_60_absent": not bool({49, 60}.intersection(source_counts)),
        "only_training_pool_gaze_sources_7_and_23": set(source_counts) == {7, 23},
        "all_shards_present": all((Path(row["shard"]) / "decision.jsonl.gz").is_file() for row in sessions),
    }
    report = {
        "scope": "eight-phase matched gaze delayed-feasibility training source",
        "project": "V10",
        "contract": str((ROOT / "docs" / "V10_EIGHT_PHASE_GAZE_DELAYED_FEASIBILITY_CONTRACT.md").resolve()),
        "source_reports": [
            {"path": str(cardinal_path.resolve()), "sha256": _sha256(cardinal_path)},
            {"path": str(diagonal_path.resolve()), "sha256": _sha256(diagonal_path)},
        ],
        "phase_counts": {str(key): value for key, value in phase_counts.items()},
        "gaze_source_counts": {str(key): value for key, value in source_counts.items()},
        "session_counts_by_cell": dict(cell_counts),
        "sessions": sessions,
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({"gates": result["gates"], "all_passed": result["all_passed"]}, indent=2))
    raise SystemExit(0 if result["all_passed"] else 1)
