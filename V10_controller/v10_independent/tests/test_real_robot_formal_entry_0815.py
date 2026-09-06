from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENTRY = (
    ROOT
    / "URTracker_unity"
    / "Unity_py_comunicate"
    / "main_test_0815_formal_complete_ab.py"
)
RUNNER = ROOT / "run_0811.cmd"


def test_formal_entry_pins_models_after_interactive_prompt() -> None:
    source = ENTRY.read_text(encoding="utf-8")
    assert "build_terminal_overrides_0811()" in source
    assert source.index("build_terminal_overrides_0811()") < source.index(
        'sys.argv.extend(("--outer-a-checkpoint"'
    )
    assert "FORMAL_A_CHECKPOINT" in source
    assert "FORMAL_B_CHECKPOINT" in source
    assert "RealRobotFormalCompleteABBridge0815" in source


def test_default_runner_uses_formal_complete_entry() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "main_test_0815_formal_complete_ab.py" in source
    assert "main_test_0811.py" not in source
