"""Formal operator entry using accepted complete A/B and shared 0811 runtime."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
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

from v10_policy.real_robot_formal_complete_ab_bridge_0815 import (  # noqa: E402
    FORMAL_A_CHECKPOINT,
    FORMAL_A_CHECKPOINT_SHA256,
    FORMAL_B_CHECKPOINT,
    FORMAL_B_CHECKPOINT_SHA256,
    RealRobotFormalCompleteABBridge0815,
)
from v10_policy.real_robot_terminal_entry_0811 import (  # noqa: E402
    TerminalEntryCancelled0811,
    build_terminal_overrides_0811,
)
import v10_policy.real_robot_outer_bridge_0811 as legacy_bridge  # noqa: E402


MAIN_0811 = HERE / "main_test_0811.py"


def _configure_inference_runtime() -> None:
    torch.set_num_threads(INFERENCE_CPU_THREADS)
    if torch.get_num_interop_threads() != INFERENCE_INTEROP_THREADS:
        torch.set_num_interop_threads(INFERENCE_INTEROP_THREADS)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "formal complete A/B requires CUDA inference; "
            "the selected PyTorch runtime cannot use CUDA"
        )
    torch.empty(1, device=INFERENCE_DEVICE)
    torch.cuda.synchronize()


def _install_formal_bridge() -> None:
    legacy_bridge.RealRobotOuterBridge0811 = RealRobotFormalCompleteABBridge0815
    legacy_bridge.EXPECTED_A_CHECKPOINT_SHA256 = FORMAL_A_CHECKPOINT_SHA256
    legacy_bridge.EXPECTED_B_CHECKPOINT_SHA256 = FORMAL_B_CHECKPOINT_SHA256


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _prepare_arguments() -> None:
    if len(sys.argv) == 1:
        try:
            values = build_terminal_overrides_0811()
        except TerminalEntryCancelled0811 as exc:
            raise SystemExit(str(exc)) from exc
        args = []
        for name, value in values.items():
            if value is not None and value != "":
                args.extend((_flag(name), str(value)))
        sys.argv = [str(MAIN_0811), *args]
    if "--outer-a-checkpoint" not in sys.argv:
        sys.argv.extend(("--outer-a-checkpoint", str(FORMAL_A_CHECKPOINT)))
    if "--outer-b-checkpoint" not in sys.argv:
        sys.argv.extend(("--outer-b-checkpoint", str(FORMAL_B_CHECKPOINT)))


if __name__ == "__main__":
    _configure_inference_runtime()
    _prepare_arguments()
    _install_formal_bridge()
    runpy.run_path(str(MAIN_0811), run_name="__main__")
