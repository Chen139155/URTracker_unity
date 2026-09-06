from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_v10_final_k30_k60_fresh_ab.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("fresh_ab_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_long_completion_uses_registered_budgets_not_gym_flag() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'row["decision_count"] == 600' in source
    assert 'row["physical_step_count"] == 15_000' in source
    assert 'row["finite"]' in source
    assert 'not row["numerical_failure"]' in source


def test_b_resume_requires_repaired_a_and_absent_b_report() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'a_status == "final_multimodal_simulation_candidate"' in source
    assert 'existing.get("condition_B") is None' in source
    assert 'not (Path(CONDITIONS["B"]["output"]) / "report.json").exists()' in source
