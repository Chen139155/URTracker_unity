"""Unified operator entry for the pinned 10 Hz engineering A/B models."""

from __future__ import annotations

import os
import runpy
from pathlib import Path
import sys


INFERENCE_CPU_THREADS = 2
INFERENCE_INTEROP_THREADS = 1
INFERENCE_DEVICE = "cuda"
os.environ["OMP_NUM_THREADS"] = str(INFERENCE_CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(INFERENCE_CPU_THREADS)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V10_SRC = ROOT / "v10_independent" / "src"
for value in (str(V10_SRC), str(HERE)):
    if value not in sys.path:
        sys.path.insert(0, value)

import torch  # noqa: E402

from v10_policy.real_robot_engineering_small_a_bridge_0814 import (  # noqa: E402
    ENGINEERING_SMALL_A_CHECKPOINT_SHA256,
)
from v10_policy.real_robot_engineering_small_ab_bridge_0814 import (  # noqa: E402
    RealRobotEngineeringSmallABBridge0814,
)
from v10_policy.real_robot_engineering_small_b_bridge_0814 import (  # noqa: E402
    ENGINEERING_SMALL_B_CHECKPOINT_SHA256,
)
from v10_policy.real_robot_terminal_entry_0811 import (  # noqa: E402
    TerminalEntryCancelled0811,
    build_terminal_overrides_0811,
)
import v10_policy.real_robot_outer_bridge_0811 as legacy_bridge  # noqa: E402


A_CHECKPOINT = ROOT / "v10_independent" / "reports" / "V10_10HZ_ENGINEERING_SMALL_A_20260814" / "engineering_small_A_10hz.checkpoint.pt"
B_CHECKPOINT = ROOT / "v10_independent" / "reports" / "V10_10HZ_ENGINEERING_SMALL_B_20260814" / "engineering_small_B_10hz.checkpoint.pt"
MAIN_0811 = HERE / "main_test_0811.py"


def _configure_inference_runtime() -> None:
    torch.set_num_threads(INFERENCE_CPU_THREADS)
    if torch.get_num_interop_threads() != INFERENCE_INTEROP_THREADS:
        torch.set_num_interop_threads(INFERENCE_INTEROP_THREADS)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "0814 engineering-small A/B requires CUDA inference; "
            "the selected PyTorch runtime cannot use CUDA"
        )
    # Initialize the CUDA context before any robot or Unity runtime is started.
    torch.empty(1, device=INFERENCE_DEVICE)
    torch.cuda.synchronize()


def _install_engineering_bridge() -> None:
    legacy_bridge.RealRobotOuterBridge0811 = RealRobotEngineeringSmallABBridge0814
    legacy_bridge.EXPECTED_A_CHECKPOINT_SHA256 = (
        ENGINEERING_SMALL_A_CHECKPOINT_SHA256
    )
    legacy_bridge.EXPECTED_B_CHECKPOINT_SHA256 = (
        ENGINEERING_SMALL_B_CHECKPOINT_SHA256
    )


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _prepare_arguments() -> None:
    if len(sys.argv) == 1:
        try:
            values = build_terminal_overrides_0811()
        except TerminalEntryCancelled0811 as exc:
            raise SystemExit(str(exc)) from exc
        condition = str(values["outer_condition"]).upper()
        if condition not in {"A", "B"}:
            raise SystemExit("0814 engineering-small entry permits only A or B")
        if values["experiment_protocol"] != "none":
            raise SystemExit("engineering-small A/B is commissioning-only and cannot run a formal protocol")
        args = []
        for name, value in values.items():
            if value is not None and value != "":
                args.extend((_flag(name), str(value)))
        sys.argv = [str(MAIN_0811), *args]
    elif "--outer-condition" not in sys.argv:
        raise SystemExit("specify --outer-condition A or B")
    condition_index = sys.argv.index("--outer-condition") + 1
    if sys.argv[condition_index].upper() not in {"A", "B"}:
        raise SystemExit("0814 engineering-small entry permits only A or B")
    if "--experiment-protocol" in sys.argv:
        protocol = sys.argv[sys.argv.index("--experiment-protocol") + 1]
        if protocol != "none":
            raise SystemExit("engineering-small A/B is commissioning-only and cannot run a formal protocol")
    if "--outer-a-checkpoint" not in sys.argv:
        sys.argv.extend(("--outer-a-checkpoint", str(A_CHECKPOINT)))
    if "--outer-b-checkpoint" not in sys.argv:
        sys.argv.extend(("--outer-b-checkpoint", str(B_CHECKPOINT)))


if __name__ == "__main__":
    _configure_inference_runtime()
    _prepare_arguments()
    _install_engineering_bridge()
    runpy.run_path(str(MAIN_0811), run_name="__main__")
