"""Train and evaluate complete 10 Hz condition A on the accepted frozen B."""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import continue_v10_10hz_final_b_after_gate_name_fix as b_continuation  # noqa: E402
import evaluate_v10_10hz_matched_exploration_small_a as identity  # noqa: E402
import evaluate_v10_processed_gaze_delayed_feasibility_small_a as gaze_gate  # noqa: E402
import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_10hz_final_b as final_b  # noqa: E402
import train_v10_10hz_paired_gaze_causal_small_a as causal  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
import train_v10_gaze_delayed_feasibility_small_a as delayed  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.paired_gaze_causal_task_first_sac import (  # noqa: E402
    DevicePairedGazeCausalTaskFirstSAC,
)
from v10_candidates.processed_delayed_feasible_gaze_task_first_sac import (  # noqa: E402
    DeviceProcessedDelayedFeasibleGazeTaskFirstSAC,
)
from v10_env.approved_simulation import (  # noqa: E402
    ACTION_PROFILE,
    OBSERVATION_PROFILES,
    PARAMETER_MAPPING,
    assert_approved_simulation_config,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)
from v10_policy.outer_timing import OuterTimingProfile  # noqa: E402


CONTRACT = (
    ROOT
    / "docs"
    / "V10_10HZ_COMPLETE_A_ON_FROZEN_B_EXECUTION_CONTRACT_0815.md"
)
EXECUTION_AMENDMENT = (
    ROOT / "docs" / "V10_10HZ_FINAL_B_THEN_A_EXECUTION_AMENDMENT_0814.md"
)
ACCEPTED_B_ROOT = ROOT / "reports" / "V10_10HZ_FINAL_B_ACTOR_ROUTE_20260814"
ACCEPTED_B = ACCEPTED_B_ROOT / "final_B_10hz.checkpoint.pt"
ACCEPTED_B_REPORT = ACCEPTED_B_ROOT / "report.json"
ACCEPTED_B_SHA256 = (
    "272665e4f7974cdffeb2305f5b2bca31f3123780fb443246afdeaba4c633c042"
)
CAUSAL_SOURCE = (
    ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_GAZE_RESPONSE_20260814"
)
DELAYED_SOURCE = (
    ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_EIGHT_PHASE_SOURCE_20260814"
)
OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_COMPLETE_A_ON_FINAL_B_20260815"
GRID_STEP = 0.025


def _configure_complete_delayed_source() -> None:
    delayed.SOURCE = DELAYED_SOURCE
    delayed.DeviceDelayedFeasibleGazeTaskFirstSAC = (
        DeviceProcessedDelayedFeasibleGazeTaskFirstSAC
    )
    delayed.EXPECTED_SESSIONS = 576
    delayed.EXPECTED_TRANSITIONS = 120_960
    delayed.EXPECTED_PER_CELL = 20_160


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _tensor_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def _states_equal(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> bool:
    return left.keys() == right.keys() and all(
        torch.equal(left[name], right[name]) for name in left
    )


def _nested_states_equal(
    left: dict[str, dict[str, torch.Tensor]],
    right: dict[str, dict[str, torch.Tensor]],
) -> bool:
    return left.keys() == right.keys() and all(
        _states_equal(left[name], right[name]) for name in left
    )


def _state_changed(
    before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]
) -> bool:
    return before.keys() == after.keys() and any(
        not torch.equal(before[name], after[name]) for name in before
    )


def _compatibility(config: Any) -> dict[str, Any]:
    source_paths = {
        "runner": Path(__file__).resolve(),
        "contract": CONTRACT.resolve(),
        "execution_amendment": EXECUTION_AMENDMENT.resolve(),
        "accepted_B_report": ACCEPTED_B_REPORT.resolve(),
        "causal_source_report": (CAUSAL_SOURCE / "report.json").resolve(),
        "delayed_source_report": (DELAYED_SOURCE / "report.json").resolve(),
        "causal_trainer": Path(causal.__file__).resolve(),
        "delayed_trainer": Path(delayed.__file__).resolve(),
        "processed_learner": (
            ROOT
            / "src"
            / "v10_candidates"
            / "processed_delayed_feasible_gaze_task_first_sac.py"
        ).resolve(),
    }
    return {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "parameter_mapping": config.impedance_parameter_mapping,
        "timing": common.TIMING.manifest(),
        "simulation_safety_layer_enabled": bool(
            config.simulation_safety_layer_enabled
        ),
        "seeds": {
            "training": legacy72.TRAIN_SEED,
            "scheduler": legacy72.SCHEDULER_SEED,
            "validation": legacy72.VALIDATION_SEED,
            "test": legacy72.TEST_SEED,
            "long": legacy72.LONG_SEED,
        },
        "source_hashes": {
            name: _sha256(path) for name, path in source_paths.items()
        },
    }


def _declared_source_coverage() -> dict[str, Any]:
    causal_report = json.loads(
        (CAUSAL_SOURCE / "report.json").read_text(encoding="utf-8")
    )
    delayed_report = json.loads(
        (DELAYED_SOURCE / "report.json").read_text(encoding="utf-8")
    )
    role_totals = causal_report["replay_role_totals"]
    cell_coverage = causal_report["cell_coverage"]
    causal_gates = causal_report["gates"]
    delayed_gates = delayed_report["gates"]
    exact_historical_actionable_counts = sorted(
        int(value["qualified_actionable_sessions"])
        for value in cell_coverage.values()
    )
    return {
        "causal": {
            "session_count": len(causal_report["sessions"]),
            "role_totals": role_totals,
            "cell_count": len(cell_coverage),
            "qualified_actionable_sessions_by_cell": {
                key: int(value["qualified_actionable_sessions"])
                for key, value in cell_coverage.items()
            },
            "exact_historical_actionable_count_multiset": (
                exact_historical_actionable_counts
            ),
            "minimum_separated_action_values_by_cell": min(
                len(value["separated_action_values"])
                for value in cell_coverage.values()
            ),
            "minimum_action_span_by_cell": min(
                float(value["action_span"]) for value in cell_coverage.values()
            ),
            "minimum_outcome_span_by_cell": min(
                float(value["outcome_span"]) for value in cell_coverage.values()
            ),
            "historical_report_all_passed": bool(causal_report["all_passed"]),
            "historical_failed_gate_retained": not bool(
                causal_gates["at_least_eight_qualified_gaze_sessions_each_cell"]
            ),
        },
        "delayed": {
            "session_count": len(delayed_report["sessions"]),
            "phase_counts": delayed_report["phase_counts"],
            "gaze_source_counts": delayed_report["gaze_source_counts"],
            "session_counts_by_cell": delayed_report["session_counts_by_cell"],
            "gates": delayed_gates,
        },
        "gates": {
            "causal_exact_144_complete_sessions": len(causal_report["sessions"])
            == 144,
            "causal_nonzero_actionable_and_consequence_roles": (
                int(role_totals["gaze_actionable"]) > 0
                and int(role_totals["gaze_consequence"]) > 0
            ),
            "causal_all_six_cells_present": len(cell_coverage) == 6,
            "causal_repeated_qualified_actionable_histories_every_cell": all(
                int(value["qualified_actionable_sessions"]) >= 6
                for value in cell_coverage.values()
            ),
            "causal_action_and_outcome_support_every_cell": all(
                len(value["separated_action_values"]) >= 3
                and float(value["action_span"]) > 0.0
                and float(value["outcome_span"]) > 0.0
                for value in cell_coverage.values()
            ),
            "causal_responsive_consequences_every_ability": bool(
                causal_gates["responsive_consequences_repeat_every_ability"]
            ),
            "causal_persistent_low_never_manufactures_response": bool(
                causal_gates["persistent_low_never_manufactures_response"]
            ),
            "historical_six_vs_eight_discrepancy_preserved_not_rewritten": (
                exact_historical_actionable_counts == [6, 7, 12, 14, 24, 24]
                and not bool(causal_report["all_passed"])
            ),
            "delayed_exact_576_complete_sessions": len(delayed_report["sessions"])
            == 576,
            "delayed_exact_eight_equal_phases": (
                len(delayed_report["phase_counts"]) == 8
                and set(delayed_report["phase_counts"].values()) == {72}
            ),
            "delayed_exact_six_equal_cells": (
                len(delayed_report["session_counts_by_cell"]) == 6
                and set(delayed_report["session_counts_by_cell"].values()) == {96}
            ),
            "delayed_only_approved_training_gaze_sources": set(
                delayed_report["gaze_source_counts"]
            )
            == {"7", "23"},
            "delayed_all_source_integrity_gates_passed": all(
                bool(value) for value in delayed_gates.values()
            ),
        },
    }


def _normal_identity_before_update(
    b_checkpoint: dict[str, Any], contract: ActionContract
) -> dict[str, Any]:
    a = DeviceProcessedDelayedFeasibleGazeTaskFirstSAC(
        base_training_state=b_checkpoint["learner"],
        action_contract=contract,
        seed=legacy72.TRAIN_SEED,
        gamma=float(common.TIMING.learner_gamma) ** 40,
        hidden_dim=48,
        adapter_hidden_dim=32,
        delayed_hidden_dim=32,
        device="cpu",
    )
    b = final_b._new_b(
        __import__("train_v10_final_balanced_72_level_no_gaze")._no_gaze_config(),
        device="cpu",
    )
    b.load_inference_state(b_checkpoint["learner"])
    return identity._normal_identity(a, b)


def _processed_gaze_timing_sensitivity() -> dict[str, Any]:
    from v10_candidates.gaze_processor_task_first_sac import CausalGazeProcessor

    processor = CausalGazeProcessor()
    correct = torch.zeros((1, 40, 1), dtype=torch.float32)
    shifted = torch.zeros((1, 40, 1), dtype=torch.float32)
    correct[0, 35:, 0] = 1.0
    shifted[0, 30:35, 0] = 1.0
    with torch.no_grad():
        correct_value = float(processor(correct)[0, -1, 0])
        shifted_value = float(processor(shifted)[0, -1, 0])
        normal_value = float(processor(torch.zeros_like(correct))[0, -1, 0])
    return {
        "correct_processed_latest": correct_value,
        "shifted_processed_latest": shifted_value,
        "normal_processed_latest": normal_value,
        "passed": (
            correct_value > shifted_value + 1e-12
            and np.isclose(normal_value, 0.0, atol=0.0, rtol=0.0)
        ),
    }


def _real_first_update_probe(
    b_checkpoint: dict[str, Any], contract: ActionContract
) -> dict[str, Any]:
    _configure_complete_delayed_source()
    source_report = json.loads(
        (CAUSAL_SOURCE / "report.json").read_text(encoding="utf-8")
    )
    causal_replay, causal_reconstruction = causal.reconstruct_paired_causal_replay(
        source_report, contract, float(common.TIMING.learner_gamma)
    )
    causal_learner = DevicePairedGazeCausalTaskFirstSAC(
        base_training_state=b_checkpoint["learner"],
        action_contract=contract,
        seed=legacy72.TRAIN_SEED,
        gamma=float(common.TIMING.learner_gamma) ** 40,
        hidden_dim=48,
        adapter_hidden_dim=32,
        device="cuda",
    )
    causal_frozen_before = copy.deepcopy(causal_learner.frozen_base_states())
    causal_adapter_before = {
        "first": _tensor_state(causal_learner.therapeutic_critics.first.adapter),
        "second": _tensor_state(causal_learner.therapeutic_critics.second.adapter),
    }
    causal_replay.reset_pass()
    causal_result = causal_learner.update(
        causal_replay.sample_pass_batch(causal.PER_CELL)
    )
    causal_frozen_after = causal_learner.frozen_base_states()
    causal_adapter_after = {
        "first": _tensor_state(causal_learner.therapeutic_critics.first.adapter),
        "second": _tensor_state(causal_learner.therapeutic_critics.second.adapter),
    }

    delayed_report = json.loads(
        (DELAYED_SOURCE / "report.json").read_text(encoding="utf-8")
    )
    delayed_replay, delayed_reconstruction = delayed.reconstruct_delayed_replay(
        delayed_report, contract
    )
    delayed_learner = DeviceProcessedDelayedFeasibleGazeTaskFirstSAC(
        base_training_state=b_checkpoint["learner"],
        action_contract=contract,
        seed=legacy72.TRAIN_SEED,
        gamma=float(common.TIMING.learner_gamma) ** 40,
        hidden_dim=48,
        adapter_hidden_dim=32,
        delayed_hidden_dim=32,
        device="cuda",
    )
    delayed_learner.load_causal_state(causal_learner.state_dict())
    delayed_parent_before = copy.deepcopy(delayed_learner.frozen_parent_states())
    delayed_path_before = _tensor_state(
        delayed_learner.delayed_feasibility_critics
    )
    delayed_replay.reset_pass()
    delayed_result = delayed_learner.update_delayed_feasibility(
        delayed_replay.sample_pass_batch(delayed.PER_CELL)
    )
    delayed_parent_after = delayed_learner.frozen_parent_states()
    delayed_path_after = _tensor_state(delayed_learner.delayed_feasibility_critics)

    gates = {
        "causal_replay_has_six_equal_cells": (
            len(causal_reconstruction["transition_counts_by_cell"]) == 6
            and len(set(causal_reconstruction["transition_counts_by_cell"].values()))
            == 1
        ),
        "delayed_replay_has_six_equal_cells": (
            len(delayed_reconstruction["target_counts_by_cell"]) == 6
            and len(set(delayed_reconstruction["target_counts_by_cell"].values()))
            == 1
        ),
        "causal_first_update_finite": bool(causal_result.all_finite),
        "causal_first_update_changes_only_gaze_adapter": (
            _nested_states_equal(causal_frozen_before, causal_frozen_after)
            and all(
                _state_changed(causal_adapter_before[name], causal_adapter_after[name])
                for name in causal_adapter_before
            )
        ),
        "delayed_first_update_finite": bool(delayed_result.all_finite),
        "delayed_first_update_preserves_B_and_causal_parent": (
            _nested_states_equal(delayed_parent_before, delayed_parent_after)
        ),
        "delayed_first_update_changes_only_delayed_gaze_path": _state_changed(
            delayed_path_before, delayed_path_after
        ),
    }
    return {
        "causal_reconstruction": causal_reconstruction,
        "delayed_reconstruction": delayed_reconstruction,
        "causal_update": causal_result.__dict__,
        "delayed_update": delayed_result.__dict__,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def preflight() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("complete A requires the approved CUDA environment")
    accepted_report = json.loads(ACCEPTED_B_REPORT.read_text(encoding="utf-8"))
    b_checkpoint = torch.load(ACCEPTED_B, map_location="cpu", weights_only=False)
    config = legacy72.approved_simulation_config("A")
    simulation_config = assert_approved_simulation_config(config, "A")
    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    compatibility = _compatibility(config)
    coverage = _declared_source_coverage()
    normal = _normal_identity_before_update(b_checkpoint, contract)
    sensitivity = _processed_gaze_timing_sensitivity()
    update_probe = _real_first_update_probe(b_checkpoint, contract)
    gates = {
        "approved_contract_present": CONTRACT.is_file(),
        "execution_amendment_present": EXECUTION_AMENDMENT.is_file(),
        "accepted_B_report_passed": (
            accepted_report.get("status") == "complete_10hz_B_candidate"
            and bool(accepted_report.get("all_passed"))
        ),
        "accepted_B_checkpoint_hash_exact": _sha256(ACCEPTED_B)
        == ACCEPTED_B_SHA256,
        "accepted_B_report_checkpoint_hash_exact": (
            accepted_report.get("checkpoint_sha256") == ACCEPTED_B_SHA256
        ),
        "accepted_B_is_true_12D": (
            b_checkpoint.get("condition") == "B"
            and int(b_checkpoint.get("observation_dim", -1)) == 12
        ),
        "approved_effective_A_config": bool(simulation_config["all_passed"]),
        "exact_10Hz_40step_0p5s_timing": (
            common.TIMING.policy_hz == 10.0
            and common.TIMING.history_steps == 40
            and common.TIMING.evidence_decisions == 5
        ),
        "configuration_revision_exact": compatibility["configuration_revision"]
        == "V10-R20260807-04",
        "observation_contract_exact": compatibility[
            "observation_contract_version"
        ]
        == "1.0-immediate-task-frame-observable",
        "A_observation_profile_exact": compatibility["observation_profile"]
        == OBSERVATION_PROFILES["A"],
        "action_contract_exact": compatibility["action_contract_version"]
        == "0.5-upper-range-calibrated",
        "action_profile_exact": compatibility["action_profile"] == ACTION_PROFILE,
        "parameter_mapping_exact": compatibility["parameter_mapping"]
        == PARAMETER_MAPPING,
        "simulator_safety_layer_disabled": not compatibility[
            "simulation_safety_layer_enabled"
        ],
        "all_source_hashes_present": all(
            len(value) == 64 for value in compatibility["source_hashes"].values()
        ),
        "all_declared_source_coverage_gates_passed": all(
            coverage["gates"].values()
        ),
        "normal_gaze_exactly_preserves_B_before_update": bool(normal["passed"]),
        "processed_gaze_timing_path_detects_correct_vs_shifted": bool(
            sensitivity["passed"]
        ),
        "real_first_update_probe_passed": bool(update_probe["all_passed"]),
        "accepted_B_hash_unchanged_after_probe": _sha256(ACCEPTED_B)
        == ACCEPTED_B_SHA256,
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "scope": "complete A zero-update and disposable-first-update preflight",
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "execution_amendment": str(EXECUTION_AMENDMENT.resolve()),
        "accepted_B_checkpoint": str(ACCEPTED_B.resolve()),
        "accepted_B_checkpoint_sha256": ACCEPTED_B_SHA256,
        "compatibility": compatibility,
        "simulation_config": simulation_config,
        "source_coverage": coverage,
        "normal_gaze_identity": normal,
        "processed_gaze_timing_sensitivity": sensitivity,
        "first_update_probe": update_probe,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def _finalize_checkpoint(
    source: Path, destination: Path, compatibility: dict[str, Any]
) -> str:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    learner_before = copy.deepcopy(payload["learner"])
    payload.update(
        {
            "project": "V10",
            "condition": "A",
            "status": "complete_10hz_A_candidate_pending_evaluation",
            "engineering_only": False,
            "paper_evidence": True,
            "compatibility": compatibility,
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
            "observation_profile": OBSERVATION_PROFILES["A"],
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "action_profile": ACTION_PROFILE,
            "parameter_mapping": PARAMETER_MAPPING,
            "decision_interval_seconds": 0.1,
            "history_steps": 40,
            "evidence_decisions": 5,
            "base_B_checkpoint": str(ACCEPTED_B.resolve()),
            "base_B_checkpoint_sha256": ACCEPTED_B_SHA256,
            "contract": str(CONTRACT.resolve()),
            "contract_sha256": _sha256(CONTRACT),
            "execution_amendment": str(EXECUTION_AMENDMENT.resolve()),
            "execution_amendment_sha256": _sha256(EXECUTION_AMENDMENT),
        }
    )
    torch.save(payload, destination)
    restored = torch.load(destination, map_location="cpu", weights_only=False)
    if learner_before.keys() != restored["learner"].keys():
        raise RuntimeError("formal A metadata changed learner sections")
    return _sha256(destination)


def train(output: Path, before: dict[str, Any]) -> dict[str, Any]:
    causal_output = output / "causal_training"
    delayed_output = output / "delayed_training"
    if causal_output.exists() or delayed_output.exists():
        raise FileExistsError("formal A training output already exists")

    causal.CONTRACT = CONTRACT
    causal_report = causal.run(
        causal_output,
        base_b_checkpoint=ACCEPTED_B,
        expected_base_b_sha256=ACCEPTED_B_SHA256,
    )
    if not causal_report["all_passed"]:
        raise RuntimeError("formal A causal gaze training failed")

    delayed.CONTRACT = CONTRACT
    _configure_complete_delayed_source()
    delayed.CURRENT_A = causal_output / "paired_gaze_causal_small_a.checkpoint.pt"
    delayed.CURRENT_A_REPORT = causal_output / "training_report.json"
    delayed.CHECKPOINT_FILENAME = "complete_A_gaze_paths.checkpoint.pt"
    delayed.CONDITION_NAME = "A_complete_on_accepted_frozen_B"
    delayed.SCOPE_NAME = "complete A approved gaze paths on accepted frozen B"
    delayed_report = delayed.run(delayed_output)
    if not delayed_report["all_passed"]:
        raise RuntimeError("formal A delayed-feasibility training failed")

    formal_checkpoint = output / "final_A_10hz.checkpoint.pt"
    checkpoint_sha256 = _finalize_checkpoint(
        Path(delayed_report["checkpoint"]),
        formal_checkpoint,
        before["compatibility"],
    )
    gates = {
        "causal_training_passed": bool(causal_report["all_passed"]),
        "delayed_training_passed": bool(delayed_report["all_passed"]),
        "causal_exact_210_updates": causal_report["training"]["total_updates"]
        == 210,
        "delayed_exact_840_updates": delayed_report["training"]["total_updates"]
        == 840,
        "both_sources_exposed_exactly_twice": (
            causal_report["training"]["exposure_minimum"] == 2
            and causal_report["training"]["exposure_maximum"] == 2
            and delayed_report["training"]["exposure_minimum"] == 2
            and delayed_report["training"]["exposure_maximum"] == 2
        ),
        "all_frozen_B_and_parent_gates_passed": (
            all(causal_report["training_gates"].values())
            and all(delayed_report["training_gates"].values())
        ),
        "accepted_B_hash_unchanged": _sha256(ACCEPTED_B) == ACCEPTED_B_SHA256,
        "formal_checkpoint_written": formal_checkpoint.is_file()
        and len(checkpoint_sha256) == 64,
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "scope": "complete A gaze-path training on accepted frozen B",
        "contract": str(CONTRACT.resolve()),
        "compatibility": before["compatibility"],
        "base_B_checkpoint": str(ACCEPTED_B.resolve()),
        "base_B_checkpoint_sha256": ACCEPTED_B_SHA256,
        "causal_training": causal_report,
        "delayed_training": delayed_report,
        "checkpoint": str(formal_checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    _write_json(output / "training_report.json", report)
    return report


def _configure_final_gaze_gate(checkpoint: Path, training_report: Path) -> None:
    gaze_gate.CONTRACT = CONTRACT
    gaze_gate.TRAINED = checkpoint
    gaze_gate.TRAINING_REPORT = training_report
    gaze_gate._configure_base()
    gaze_gate.base.SCOPE_NAME = "complete A frozen quick gate on accepted complete B"


def _load_final_learners(checkpoint: Path, training_report: Path):
    _configure_final_gaze_gate(checkpoint, training_report)
    learner, b, b_path, causal_path = gaze_gate.base._learner()
    if b_path.resolve() != ACCEPTED_B.resolve():
        raise RuntimeError("complete A evaluator did not load the accepted B")
    return learner, b, b_path, causal_path


def _run_serial_subset(
    output: Path,
    *,
    learner: Any,
    config: Any,
    scenarios: Sequence[Any],
    sources: frozenset[int],
    split: str,
    timing: OuterTimingProfile = common.TIMING,
) -> tuple[list[dict[str, Any]], list[str]]:
    episodes = []
    shards = []
    for index, scenario in enumerate(scenarios):
        shard = output / f"episode_{index:04d}"
        shard.mkdir(parents=True, exist_ok=False)
        recorder = mechanism.RunRecorder(root=shard)
        environment_seed = legacy72._seed(
            legacy72.SCHEDULER_SEED, index, int(timing.policy_hz)
        )
        policy_seed = legacy72._seed(
            legacy72.TRAIN_SEED, index, int(timing.policy_hz)
        )
        torch.manual_seed(policy_seed)
        np.random.seed(policy_seed % (2**32))
        env = common.single_scenario_env(
            config,
            scenario,
            scheduler_seed=environment_seed,
            allowed_gaze_trials=sources,
            record=True,
            timing=timing,
        )
        try:
            episode = common.run_episode(
                env=env,
                config=config,
                learner=learner,
                replay=None,
                recorder=recorder,
                episode_index=index,
                split=split,
                exploration_targets=None,
                deterministic=True,
                reset_seed=environment_seed,
                timing=timing,
            )
        finally:
            env.close()
            recorder.close()
        episodes.append(mechanism._compact_episode(episode))
        shards.append(str(shard.resolve()))
    return episodes, shards


def _short_evaluation(
    output: Path, learner: Any, *, split: str
) -> dict[str, Any]:
    config = legacy72.approved_simulation_config("A")
    if split == "validation":
        scenarios = legacy72._evaluation_scenarios(
            phases=legacy72.VALIDATION_PHASES,
            period=legacy72.VALIDATION_PERIOD,
            seed_namespace=legacy72.VALIDATION_SEED,
        )
        stable = tuple(
            item for item in scenarios if item.response_branch == "stable"
        )
        lapse = tuple(
            item for item in scenarios if item.response_branch != "stable"
        )
        first = _run_serial_subset(
            output / "stable",
            learner=learner,
            config=config,
            scenarios=stable,
            sources=legacy72.VALIDATION_STABLE_GAZE,
            split="validation_A_stable",
        )
        second = _run_serial_subset(
            output / "lapse",
            learner=learner,
            config=config,
            scenarios=lapse,
            sources=legacy72.VALIDATION_LAPSE_GAZE,
            split="validation_A_lapse",
        )
        episodes = [*first[0], *second[0]]
        shards = [*first[1], *second[1]]
    else:
        scenarios = legacy72._evaluation_scenarios(
            phases=legacy72.TEST_PHASES,
            period=legacy72.TEST_PERIOD,
            seed_namespace=legacy72.TEST_SEED,
        )
        episodes, shards = _run_serial_subset(
            output,
            learner=learner,
            config=config,
            scenarios=scenarios,
            sources=legacy72.TEST_GAZE,
            split="test_A",
        )
    metrics = [
        final_b._episode_metrics(shard, episode)
        for shard, episode in zip(shards, episodes, strict=True)
    ]
    return b_continuation._short_report(metrics, split=split)


def _long_evaluation(output: Path, learner: Any) -> dict[str, Any]:
    timing = OuterTimingProfile(
        name="outer10hz_history4s_outcome0p5s_long300s",
        physical_hz=50.0,
        policy_hz=10.0,
        episode_seconds=300.0,
        history_seconds=4.0,
        evidence_seconds=0.5,
        exploration_hold_seconds=2.0,
    )
    config = replace(
        legacy72.approved_simulation_config("A"), episode_seconds=300.0
    )
    scenarios = legacy72._evaluation_scenarios(
        phases=(legacy72.TEST_PHASES[0],),
        period=legacy72.TEST_PERIOD,
        seed_namespace=legacy72.LONG_SEED,
    )
    scenarios = tuple(
        replace(
            item,
            initial_phase_rad=legacy72.TEST_PHASES[index % 2],
        )
        for index, item in enumerate(scenarios)
    )
    episodes, shards = _run_serial_subset(
        output,
        learner=learner,
        config=config,
        scenarios=scenarios,
        sources=legacy72.TEST_GAZE,
        split="long300s_A",
        timing=timing,
    )
    metrics = [
        final_b._episode_metrics(shard, episode)
        for shard, episode in zip(shards, episodes, strict=True)
    ]
    recurrence = b_continuation._renewal_after_real_withdrawal(metrics)
    gates = {
        "exact_nine_complete_300s_sessions": len(metrics) == 9
        and all(row["decision_count"] == 3000 and row["finite"] for row in metrics),
        "all_enter_qualified_maintenance": all(
            row["therapy_decisions"] > 0 for row in metrics
        ),
        "maintenance_uses_multiple_action_bins": all(
            row["therapy_action_bin_count"] >= 2 for row in metrics
        ),
        "at_least_one_eligible_later_recurrence_observed": recurrence[
            "eligible_count"
        ]
        > 0,
        "assistance_renews_after_every_eligible_recurrence": (
            recurrence["eligible_count"] > 0
            and recurrence["success_count"] == recurrence["eligible_count"]
        ),
        "zero_force_limit": all(row["force_limit_count"] == 0 for row in metrics),
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "timing": timing.manifest(),
        "metrics": metrics,
        "renewal_after_real_withdrawal": recurrence,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def _phase_measurements(shard: Path) -> dict[str, Any]:
    with np.load(shard / "physical.npz", allow_pickle=True) as payload:
        physical = {
            name: payload[name] for name in payload.files if name != "schema"
        }
    rows = final_b._load_decisions(str(shard))
    decision_groups = {
        "full_session": {int(row["decision_index"]) for row in rows},
        "recovery": {
            int(row["decision_index"]) for row in rows if row["mode"] == "recovery"
        },
        "confirmation": {
            int(row["decision_index"]) for row in rows if row["mode"] == "confirm"
        },
        "qualified_maintenance": {
            int(row["decision_index"])
            for row in rows
            if final_b._is_phase_correct_therapy_selection(row)
        },
    }
    results = {}
    physical_decisions = np.asarray(physical["decision_index"], dtype=int)
    for name, decisions in decision_groups.items():
        selected_rows = [
            row for row in rows if int(row["decision_index"]) in decisions
        ]
        mask = np.isin(physical_decisions, list(decisions))
        if not selected_rows or not np.any(mask):
            results[name] = {"available": False}
            continue
        patient_support = np.clip(
            np.asarray(physical["patient_active_task_support_n"][mask], dtype=float),
            0.0,
            None,
        )
        robot_support = np.clip(
            np.asarray(physical["robot_task_support_n"][mask], dtype=float),
            0.0,
            None,
        )
        patient_power = np.clip(
            np.asarray(physical["patient_active_task_power_w"][mask], dtype=float),
            0.0,
            None,
        )
        robot_power = np.clip(
            np.asarray(physical["robot_task_power_w"][mask], dtype=float),
            0.0,
            None,
        )
        error = np.asarray(physical["tracking_error_m"][mask], dtype=float)
        velocity = np.asarray(physical["endpoint_velocity_xy_mps"][mask], dtype=float)
        speed = np.linalg.norm(velocity, axis=1)
        acceleration = (
            np.diff(velocity, axis=0) / 0.02
            if len(velocity) > 1
            else np.zeros((1, 2), dtype=float)
        )
        jerk = (
            np.diff(acceleration, axis=0) / 0.02
            if len(acceleration) > 1
            else np.zeros((1, 2), dtype=float)
        )
        patient_impulse = float(np.sum(patient_support) * 0.02)
        robot_impulse = float(np.sum(robot_support) * 0.02)
        duration = float(np.sum(mask) * 0.02)
        actions = np.asarray(
            [float(row["requested_delta_k"]) for row in selected_rows], dtype=float
        )
        results[name] = {
            "available": True,
            "duration_s": duration,
            "patient_task_support_mean_n": float(np.mean(patient_support)),
            "patient_task_support_impulse_n_s": patient_impulse,
            "patient_positive_power_mean_w": float(np.mean(patient_power)),
            "patient_positive_work_j": float(np.sum(patient_power) * 0.02),
            "robot_task_support_mean_n": float(np.mean(robot_support)),
            "robot_task_support_impulse_n_s": robot_impulse,
            "robot_positive_power_mean_w": float(np.mean(robot_power)),
            "robot_positive_work_j": float(np.sum(robot_power) * 0.02),
            "patient_share_of_total_support": (
                patient_impulse / (patient_impulse + robot_impulse)
                if patient_impulse + robot_impulse > 1e-12
                else None
            ),
            "tracking_error_median_m": float(np.median(error)),
            "tracking_error_p90_m": float(np.quantile(error, 0.90)),
            "qualified_fraction": float(np.mean(error <= 0.020)),
            "endpoint_speed_mean_mps": float(np.mean(speed)),
            "endpoint_speed_p95_mps": float(np.quantile(speed, 0.95)),
            "endpoint_acceleration_p95_mps2": float(
                np.quantile(np.linalg.norm(acceleration, axis=1), 0.95)
            ),
            "endpoint_jerk_p95_mps3": float(
                np.quantile(np.linalg.norm(jerk, axis=1), 0.95)
            ),
            "requested_delta_k_quantiles": {
                str(value): float(np.quantile(actions, value))
                for value in (0.10, 0.25, 0.50, 0.75, 0.90)
            },
            "requested_delta_k_minimum": float(np.min(actions)),
            "requested_delta_k_maximum": float(np.max(actions)),
            "requested_delta_k_exact_maximum_fraction": float(
                np.mean(np.isclose(actions, 1.2, atol=1e-12, rtol=0.0))
            ),
            "requested_delta_k_exact_minimum_fraction": float(
                np.mean(np.isclose(actions, -0.8, atol=1e-12, rtol=0.0))
            ),
            "applied_k_mean_n_per_m": float(
                np.mean(np.asarray(physical["applied_k_n_per_m"][mask], dtype=float))
            ),
            "force_limit_count": int(
                np.sum(np.asarray(physical["robot_force_limited"][mask], dtype=bool))
            ),
        }
    return results


def _aggregate_measurements(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    phases = sorted({phase for row in rows for phase in row["phases"]})
    result = {}
    for phase in phases:
        available = [
            row["phases"][phase]
            for row in rows
            if row["phases"][phase].get("available")
        ]
        keys = sorted(
            {
                key
                for value in available
                for key, item in value.items()
                if key not in {"available", "requested_delta_k_quantiles"}
                and isinstance(item, (int, float))
                and item is not None
            }
        )
        result[phase] = {
            "session_count": len(available),
            "participant_level_mean": {
                key: float(np.mean([float(value[key]) for value in available]))
                for key in keys
                if all(key in value and value[key] is not None for value in available)
            },
        }
    return result


def _paired_ab_report(
    a_metrics: Sequence[dict[str, Any]], b_metrics: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    def key(row: dict[str, Any]) -> tuple[float, str, float]:
        return (
            round(float(row["ability"]), 12),
            str(row["branch"]),
            round(float(row["phase"]), 12),
        )

    b_by_key = {key(row): row for row in b_metrics}
    pairs = []
    primary = (
        "patient_task_support_mean_n",
        "patient_task_support_impulse_n_s",
        "patient_positive_power_mean_w",
        "patient_positive_work_j",
        "robot_task_support_mean_n",
        "robot_task_support_impulse_n_s",
        "robot_positive_power_mean_w",
        "robot_positive_work_j",
        "patient_share_of_total_support",
        "tracking_error_median_m",
        "tracking_error_p90_m",
        "qualified_fraction",
        "endpoint_speed_mean_mps",
        "endpoint_speed_p95_mps",
        "endpoint_acceleration_p95_mps2",
        "endpoint_jerk_p95_mps3",
        "applied_k_mean_n_per_m",
    )
    for a in a_metrics:
        b = b_by_key.get(key(a))
        if b is None:
            continue
        phase_differences = {}
        for phase in ("full_session", "qualified_maintenance"):
            left = a["phases"][phase]
            right = b["phases"][phase]
            if not left.get("available") or not right.get("available"):
                phase_differences[phase] = {"available": False}
                continue
            phase_differences[phase] = {
                "available": True,
                "A_absolute": {name: left[name] for name in primary},
                "B_absolute": {name: right[name] for name in primary},
                "A_minus_B": {
                    name: float(left[name] - right[name])
                    for name in primary
                    if left[name] is not None and right[name] is not None
                },
            }
        pairs.append(
            {
                "ability": a["ability"],
                "branch": a["branch"],
                "phase": a["phase"],
                "phases": phase_differences,
            }
        )
    aggregate = {}
    for phase in ("full_session", "qualified_maintenance"):
        usable = [row["phases"][phase] for row in pairs if row["phases"][phase]["available"]]
        aggregate[phase] = {
            "pair_count": len(usable),
            "participant_level_mean_A": {
                name: float(np.mean([row["A_absolute"][name] for row in usable]))
                for name in primary
            },
            "participant_level_mean_B": {
                name: float(np.mean([row["B_absolute"][name] for row in usable]))
                for name in primary
            },
            "participant_level_mean_A_minus_B": {
                name: float(np.mean([row["A_minus_B"][name] for row in usable]))
                for name in primary
            },
        }
    gates = {
        "exact_18_matched_test_sessions": len(pairs) == 18,
        "all_pairs_have_full_and_qualified_measurements": all(
            row["phases"]["full_session"]["available"]
            and row["phases"]["qualified_maintenance"]["available"]
            for row in pairs
        ),
        "all_required_absolute_and_paired_metrics_reported": all(
            all(
                name in row["phases"][phase]["A_minus_B"]
                for name in primary
            )
            for row in pairs
            for phase in ("full_session", "qualified_maintenance")
        ),
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "interpretation": (
            "Tracking is task-state coverage. Therapeutic interpretation uses "
            "participant contribution jointly with robot substitution and kinematics; "
            "no A-superiority threshold is invented for this simulation comparison."
        ),
        "pairs": pairs,
        "aggregate": aggregate,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def evaluate(output: Path, training: dict[str, Any]) -> dict[str, Any]:
    checkpoint = Path(training["checkpoint"])
    training_report = output / "training_report.json"
    learner, _, b_path, causal_path = _load_final_learners(
        checkpoint, training_report
    )
    b_hash_before = _sha256(b_path)
    causal_hash_before = _sha256(causal_path)
    a_hash_before = _sha256(checkpoint)

    quick = gaze_gate.base.run(output / "quick_gate")
    if not quick["all_passed"]:
        return {
            "status": "complete_10hz_A_quick_scientific_gate_failed",
            "quick_gate": quick,
            "all_passed": False,
        }

    validation = _short_evaluation(
        output / "validation", learner, split="validation"
    )
    if not validation["all_passed"]:
        return {
            "status": "complete_10hz_A_validation_scientific_gate_failed",
            "quick_gate": quick,
            "validation": validation,
            "all_passed": False,
        }
    test = _short_evaluation(output / "test", learner, split="test")
    if not test["all_passed"]:
        return {
            "status": "complete_10hz_A_test_scientific_gate_failed",
            "quick_gate": quick,
            "validation": validation,
            "test": test,
            "all_passed": False,
        }
    long = _long_evaluation(output / "long", learner)
    if not long["all_passed"]:
        return {
            "status": "complete_10hz_A_long_scientific_gate_failed",
            "quick_gate": quick,
            "validation": validation,
            "test": test,
            "long": long,
            "all_passed": False,
        }

    a_test_measurements = []
    for metric in test["metrics"]:
        a_test_measurements.append(
            {
                "ability": metric["ability"],
                "branch": metric["branch"],
                "phase": metric["phase"],
                "phases": _phase_measurements(Path(metric["shard"])),
            }
        )
    b_report = json.loads(ACCEPTED_B_REPORT.read_text(encoding="utf-8"))
    b_test_measurements = []
    for metric in b_report["test"]["metrics"]:
        b_test_measurements.append(
            {
                "ability": metric["ability"],
                "branch": metric["branch"],
                "phase": metric["phase"],
                "phases": _phase_measurements(Path(metric["shard"])),
            }
        )
    measurement_coverage = {
        "required": [
            "participant task-direction support and impulse",
            "participant positive power and work",
            "robot task-direction support and impulse",
            "robot positive power and work",
            "participant share of total support",
            "task performance",
            "endpoint speed, acceleration and jerk",
            "requested/applied assistance and boundary occupancy",
        ],
        "phases": [
            "full_session",
            "recovery",
            "confirmation",
            "qualified_maintenance",
        ],
        "A_test_absolute": _aggregate_measurements(a_test_measurements),
        "B_test_absolute": _aggregate_measurements(b_test_measurements),
        "unavailable_planned_real_robot_only": [
            "direct voluntary muscle force or EMG",
            "UR joint current and controller target moment",
        ],
    }
    paired_ab = _paired_ab_report(a_test_measurements, b_test_measurements)

    frozen = {
        "accepted_B_checkpoint_unchanged": _sha256(b_path) == b_hash_before
        == ACCEPTED_B_SHA256,
        "causal_checkpoint_unchanged": _sha256(causal_path)
        == causal_hash_before,
        "formal_A_checkpoint_unchanged": _sha256(checkpoint) == a_hash_before,
    }
    gates = {
        "quick_normal_ability_participation_and_timing_gate_passed": bool(
            quick["all_passed"]
        ),
        "validation_passed": bool(validation["all_passed"]),
        "independent_test_passed": bool(test["all_passed"]),
        "long_sessions_passed": bool(long["all_passed"]),
        "paired_A_B_measurement_report_complete": bool(paired_ab["all_passed"]),
        "all_frozen_artifacts_unchanged": all(frozen.values()),
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "status": (
            "complete_10hz_A_candidate"
            if all(gates.values())
            else "complete_10hz_A_scientific_gate_failed"
        ),
        "quick_gate": quick,
        "validation": validation,
        "test": test,
        "long": long,
        "measurement_coverage": measurement_coverage,
        "paired_A_B": paired_ab,
        "frozen_hashes": frozen,
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def run(output: Path, *, stage: str) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    manifest = {
        "project": "V10",
        "condition": "A",
        "status": "running",
        "stage": stage,
        "started_at": datetime.now().astimezone().isoformat(),
        "contract": str(CONTRACT.resolve()),
        "contract_sha256": _sha256(CONTRACT),
        "accepted_B_checkpoint": str(ACCEPTED_B.resolve()),
        "accepted_B_checkpoint_sha256": ACCEPTED_B_SHA256,
        "runner": str(Path(__file__).resolve()),
    }
    _write_json(manifest_path, manifest)
    started = time.perf_counter()

    if stage == "evaluate":
        before = json.loads((output / "preflight.json").read_text(encoding="utf-8"))
        training = json.loads(
            (output / "training_report.json").read_text(encoding="utf-8")
        )
    else:
        retained_preflight = output / "preflight.json"
        if stage == "train" and retained_preflight.is_file():
            before = json.loads(retained_preflight.read_text(encoding="utf-8"))
            retained_runner_hash = before["compatibility"]["source_hashes"][
                "runner"
            ]
            if (
                not before["all_passed"]
                or retained_runner_hash != _sha256(Path(__file__).resolve())
                or _sha256(ACCEPTED_B) != ACCEPTED_B_SHA256
            ):
                raise RuntimeError("retained preflight is not compatible with training")
        else:
            before = preflight()
            _write_json(retained_preflight, before)
        if not before["all_passed"]:
            raise RuntimeError("complete A preflight failed")
        if stage == "preflight":
            manifest.update(
                {
                    "status": "preflight_passed",
                    "ended_at": datetime.now().astimezone().isoformat(),
                    "runtime_seconds": time.perf_counter() - started,
                }
            )
            _write_json(manifest_path, manifest)
            return before
        training = train(output, before)
        if not training["all_passed"]:
            raise RuntimeError("complete A training integrity failed")
        if stage == "train":
            manifest.update(
                {
                    "status": "training_passed",
                    "ended_at": datetime.now().astimezone().isoformat(),
                    "runtime_seconds": time.perf_counter() - started,
                }
            )
            _write_json(manifest_path, manifest)
            return training

    evaluation = evaluate(output, training)
    report = {
        "project": "V10",
        "condition": "A",
        "status": evaluation["status"],
        "runtime_seconds": time.perf_counter() - started,
        "compatibility": before["compatibility"],
        "simulation_config": before["simulation_config"],
        "preflight": before,
        "training": training,
        **evaluation,
    }
    _write_json(output / "report.json", report)
    manifest.update(
        {
            "status": report["status"],
            "ended_at": datetime.now().astimezone().isoformat(),
            "runtime_seconds": report["runtime_seconds"],
        }
    )
    _write_json(manifest_path, manifest)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument(
        "--stage",
        choices=("preflight", "train", "evaluate", "all"),
        default="all",
    )
    args = parser.parse_args()
    report = run(args.output.resolve(), stage=args.stage)
    summary = {
        "stage": args.stage,
        "status": report.get("status", "passed"),
        "gates": report.get("gates"),
        "all_passed": report["all_passed"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
