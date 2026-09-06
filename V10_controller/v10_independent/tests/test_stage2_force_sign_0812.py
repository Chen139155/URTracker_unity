from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
RUNNER = (
    WORKSPACE_ROOT
    / "URTracker_unity"
    / "Unity_py_comunicate"
    / "stage2_force_sign_0812.py"
)


def test_stage2_runner_has_frozen_direction_order_and_freedrive_boundary() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert '("+x", 0, 1.0)' in source
    assert '("-x", 0, -1.0)' in source
    assert '("+y", 1, 1.0)' in source
    assert '("-y", 1, -1.0)' in source
    assert "PassiveStationaryRecorder0811" in source
    assert '"known_damaged_not_used"' in source
    assert '"robot_command_api_used": True' in source
    assert "PLANAR_SELECTION_VECTOR = [1, 1, 0, 0, 0, 0]" in source
    assert "planar_mode.enter()" in source
    assert "planar_mode.exit()" in source
    assert "ProgrammaticPlanarCompliance0812(recorder.robotModel)" in source
    assert "URBasic.urScriptExt.UrScriptExt(" not in source
    assert '"planar_mode_exit_ok": planar_mode_exit_ok' in source
    assert "operator_confirmed_xy_mobility" in source
    assert "freedrive_mode" not in source
    assert "APPROVED_START_POSE" in source
    assert "PROTECTION_FORCE_N = 30.0" in source
    assert "CAPTURE_SECONDS = 1.0" in source

    forbidden_calls = {
        "send_force_mode_command",
        "init_force_remote",
        "set_force_remote",
        "reset_error",
        "update_admittance_params",
    }
    called_names = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert forbidden_calls.isdisjoint(called_names)
    assert "force_mode" in called_names
    assert "end_force_mode" in called_names
