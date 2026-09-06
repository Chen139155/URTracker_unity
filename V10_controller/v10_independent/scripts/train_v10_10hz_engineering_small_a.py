"""Train the approved engineering-only gaze A on the retained small B."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_10hz_paired_gaze_causal_small_a as causal  # noqa: E402
import train_v10_gaze_delayed_feasibility_small_a as delayed  # noqa: E402
from v10_candidates.processed_delayed_feasible_gaze_task_first_sac import (  # noqa: E402
    DeviceProcessedDelayedFeasibleGazeTaskFirstSAC,
)


CONTRACT = ROOT / "docs" / "V10_10HZ_ENGINEERING_SMALL_A_CONTRACT.md"
ENGINEERING_B = (
    ROOT
    / "reports"
    / "V10_10HZ_ENGINEERING_SMALL_B_20260814"
    / "engineering_small_B_10hz.checkpoint.pt"
)
CAUSAL_OUTPUT = (
    ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_A_CAUSAL_20260814"
)
OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_A_20260814"
PINNED_B_SHA256 = "3c057bac35976d596246a6da09e321e92a317530663f4ce2184191582735c1a0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_state(state: dict) -> dict:
    return {
        key: value.detach().cpu().clone()
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
    }


def finalize_checkpoint_metadata(checkpoint_path: Path) -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    learner_tensors_before = {
        section: _tensor_state(values)
        for section, values in checkpoint["learner"].items()
        if isinstance(values, dict)
    }
    original_condition = checkpoint["condition"]
    checkpoint.update(
        {
            "condition": "A",
            "training_condition": original_condition,
            "status": "engineering_small_A_10hz",
            "engineering_only": True,
            "paper_evidence": False,
            "configuration_revision": "V10-R20260807-04",
            "observation_contract_version": (
                "1.0-immediate-task-frame-observable"
            ),
            "action_contract_version": "0.5-upper-range-calibrated",
            "decision_interval_seconds": 0.1,
            "history_steps": 40,
            "evidence_decisions": 5,
            "timing": {
                "name": "outer10hz_history4s_outcome0p5s",
                "decision_interval_seconds": 0.1,
                "history_steps": 40,
                "evidence_decisions": 5,
            },
            "observation_profile": (
                "global_target_task_local_interaction_robot_force_gaze_applied_k"
            ),
            "action_profile": "k_coupled_d_fixed_m_dk_m080_p120",
            "impedance_parameter_mapping": "simulation_piecewise_k6_k30_k60",
            "contract": str(CONTRACT.resolve()),
            "contract_sha256": _sha256(CONTRACT),
        }
    )
    torch.save(checkpoint, checkpoint_path)
    restored = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for section, values in learner_tensors_before.items():
        after = _tensor_state(restored["learner"][section])
        if values.keys() != after.keys() or any(
            not torch.equal(values[name], after[name]) for name in values
        ):
            raise RuntimeError(f"checkpoint metadata repair changed {section} tensors")
    return _sha256(checkpoint_path)


def run(output: Path) -> dict:
    if output.exists() or CAUSAL_OUTPUT.exists():
        raise FileExistsError(output if output.exists() else CAUSAL_OUTPUT)
    if _sha256(ENGINEERING_B) != PINNED_B_SHA256:
        raise RuntimeError("engineering B checkpoint does not match its pinned hash")

    causal.CONTRACT = CONTRACT
    causal_report = causal.run(
        CAUSAL_OUTPUT,
        base_b_checkpoint=ENGINEERING_B,
        expected_base_b_sha256=PINNED_B_SHA256,
    )
    if not causal_report["all_passed"]:
        raise RuntimeError("engineering A causal stage failed")

    delayed.CONTRACT = CONTRACT
    delayed.SOURCE = (
        ROOT
        / "reports"
        / "V10_10HZ_CONFIG_CORRECTED_EIGHT_PHASE_SOURCE_20260814"
    )
    delayed.CURRENT_A = (
        CAUSAL_OUTPUT / "paired_gaze_causal_small_a.checkpoint.pt"
    )
    delayed.CURRENT_A_REPORT = CAUSAL_OUTPUT / "training_report.json"
    delayed.DeviceDelayedFeasibleGazeTaskFirstSAC = (
        DeviceProcessedDelayedFeasibleGazeTaskFirstSAC
    )
    delayed.EXPECTED_SESSIONS = 576
    delayed.EXPECTED_TRANSITIONS = 120_960
    delayed.EXPECTED_PER_CELL = 20_160
    delayed.CHECKPOINT_FILENAME = "engineering_small_A_10hz.checkpoint.pt"
    delayed.CONDITION_NAME = "A_engineering_small_processed_gaze"
    delayed.SCOPE_NAME = "engineering-only eight-phase processed-gaze small A"
    report = delayed.run(output)
    checkpoint_path = Path(report["checkpoint"])
    report["checkpoint_sha256"] = finalize_checkpoint_metadata(checkpoint_path)
    report["engineering_only"] = True
    report["paper_evidence"] = False
    report["configuration_revision"] = "V10-R20260807-04"
    report["observation_contract_version"] = (
        "1.0-immediate-task-frame-observable"
    )
    report["action_contract_version"] = "0.5-upper-range-calibrated"
    report["observation_profile"] = (
        "global_target_task_local_interaction_robot_force_gaze_applied_k"
    )
    report["action_profile"] = "k_coupled_d_fixed_m_dk_m080_p120"
    report["contract"] = str(CONTRACT.resolve())
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "training": report["training"],
                "training_gates": report["training_gates"],
                "checkpoint": report["checkpoint"],
                "checkpoint_sha256": report["checkpoint_sha256"],
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
