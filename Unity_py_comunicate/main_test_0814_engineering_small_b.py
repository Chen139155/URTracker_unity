"""Operator entry for the pinned 10 Hz engineering-only small B."""

from __future__ import annotations

import runpy
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V10_SRC = ROOT / "v10_independent" / "src"
for value in (str(V10_SRC), str(HERE)):
    if value not in sys.path:
        sys.path.insert(0, value)

from v10_policy.real_robot_engineering_small_b_bridge_0814 import (  # noqa: E402
    RealRobotEngineeringSmallBBridge0814,
)
from v10_policy.real_robot_terminal_entry_0811 import (  # noqa: E402
    TerminalEntryCancelled0811,
    build_terminal_overrides_0811,
)
import v10_policy.real_robot_outer_bridge_0811 as legacy_bridge  # noqa: E402


CHECKPOINT = (
    ROOT
    / "v10_independent"
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_B_20260814"
    / "engineering_small_B_10hz.checkpoint.pt"
)
MAIN_0811 = HERE / "main_test_0811.py"


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _prepare_arguments() -> None:
    if len(sys.argv) == 1:
        try:
            values = build_terminal_overrides_0811()
        except TerminalEntryCancelled0811 as exc:
            raise SystemExit(str(exc)) from exc
        if values["outer_condition"] != "B":
            raise SystemExit("0814 engineering-small entry permits controller B only")
        if values["experiment_protocol"] != "none":
            raise SystemExit(
                "engineering-small B is commissioning-only and cannot run a formal protocol"
            )
        args = []
        for name, value in values.items():
            if value is not None and value != "":
                args.extend((_flag(name), str(value)))
        sys.argv = [str(MAIN_0811), *args]
    elif "--outer-condition" not in sys.argv:
        sys.argv.extend(("--outer-condition", "B"))
    condition_index = sys.argv.index("--outer-condition") + 1
    if sys.argv[condition_index].upper() != "B":
        raise SystemExit("0814 engineering-small entry permits controller B only")
    if "--experiment-protocol" in sys.argv:
        protocol = sys.argv[sys.argv.index("--experiment-protocol") + 1]
        if protocol != "none":
            raise SystemExit(
                "engineering-small B is commissioning-only and cannot run a formal protocol"
            )
    if "--outer-b-checkpoint" not in sys.argv:
        sys.argv.extend(("--outer-b-checkpoint", str(CHECKPOINT)))


if __name__ == "__main__":
    _prepare_arguments()
    legacy_bridge.RealRobotOuterBridge0811 = RealRobotEngineeringSmallBBridge0814
    runpy.run_path(str(MAIN_0811), run_name="__main__")
