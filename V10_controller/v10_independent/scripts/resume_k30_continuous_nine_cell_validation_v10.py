"""Resume only the frozen validation after the recorded deterministic-Actor bug.

The completed 36-episode training artifacts and checkpoint are immutable.  This
runner loads that exact checkpoint and executes only the nine validation
sessions that had not begun when the mechanical error occurred.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_continuous_nine_cell_reproduction_v10 as core  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousTaskFirstSAC,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


VALIDATION_DIR = ROOT / "reports" / "E1_K30_CONTINUOUS_NINE_CELL_REPRODUCTION_validation_resume"
VALIDATED_CHECKPOINT = (
    ROOT
    / "reports"
    / "E1_K30_CONTINUOUS_NINE_CELL_REPRODUCTION.validated.checkpoint.pt"
)
FINAL_INVENTORY = (
    ROOT / "reports" / "E1_K30_CONTINUOUS_NINE_CELL_REPRODUCTION.final_inventory.json"
)


def _bool(value: str) -> bool:
    return value.strip().lower() == "true"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _recover_training_summary() -> dict:
    episodes = _read_csv(core.EPISODES_CSV)
    updates = _read_csv(core.TRAINING_CSV)
    decisions = np.load(core.DECISION_NPZ)
    physical = np.load(core.PHYSICAL_NPZ)
    cells = core._declared_cells()
    episode_counts = {
        cell: sum(row["cell_key"] == cell for row in episodes) for cell in cells
    }
    transition_counts = {
        cell: sum(
            int(row["decision_count"])
            for row in episodes
            if row["cell_key"] == cell
        )
        for cell in cells
    }
    phase_counts = {
        cell: {
            phase: sum(
                row["cell_key"] == cell
                and np.isclose(float(row["initial_phase_rad"]), phase)
                for row in episodes
            )
            for phase in core.PHASES
        }
        for cell in cells
    }
    first_update_episode = min(int(row["after_episode_index"]) for row in updates)
    replay_counts = {
        cell: sum(int(row[f"sample_count__{cell}"]) for row in updates)
        for cell in cells
    }
    warmup_cells = {
        cell: sum(
            row["cell_key"] == cell and int(row["episode_index"]) < 9
            for row in episodes
        )
        for cell in cells
    }
    structure_gates = {
        "exact_36_complete_training_episodes": len(episodes) == 36
        and all(_bool(row["completed_by_time_limit"]) for row in episodes),
        "exact_1800_training_decisions": len(decisions["decision_index"]) == 1800,
        "exact_45000_training_physical_samples": len(physical["tracking_error_m"])
        == 45000,
        "all_training_values_finite": all(
            _bool(row["finite"])
            and not _bool(row["numerical_failure"])
            for row in episodes
        )
        and all(_bool(row["all_finite"]) for row in updates),
        "no_training_robot_force_limit": all(
            int(row["robot_force_limit_count"]) == 0 for row in episodes
        ),
        "nine_cells_equal_four_episodes": set(episode_counts.values()) == {4},
        "nine_cells_equal_two_hundred_transitions": set(
            transition_counts.values()
        )
        == {200},
        "four_phases_once_per_cell": all(
            set(counts.values()) == {1} for counts in phase_counts.values()
        ),
        "first_nine_zero_update_one_episode_per_cell": first_update_episode == 8
        and set(warmup_cells.values()) == {1},
        "exact_896_joint_updates": len(updates) == core.EXPECTED_UPDATES
        and int(updates[-1]["update_index"]) == core.EXPECTED_UPDATES,
        "every_update_samples_eight_per_cell": all(
            replay_counts[cell] == core.EXPECTED_UPDATES * core.PER_CELL_BATCH
            for cell in cells
        ),
        "replay_contains_all_1800_transitions": len(decisions["decision_index"])
        == 1800,
        "training_gaze_sources_isolated": set(
            int(row["gaze_source_sequence_index"]) for row in episodes
        ).issubset(set(range(36))),
        "training_full_ordered_trace_complete": all(
            int(row["decision_count"]) == 50
            and int(row["physical_step_count"]) == 1250
            for row in episodes
        ),
    }
    assert_patient_specific_primary_gates(structure_gates)
    return {
        "recovered_from_immutable_artifacts": True,
        "episode_count": len(episodes),
        "decision_count": len(decisions["decision_index"]),
        "physical_sample_count": len(physical["tracking_error_m"]),
        "replay_size": len(decisions["decision_index"]),
        "joint_update_count": len(updates),
        "first_update_after_episode_index": first_update_episode,
        "cell_episode_counts": episode_counts,
        "cell_transition_counts": transition_counts,
        "cell_phase_counts": {
            cell: {str(phase): count for phase, count in counts.items()}
            for cell, counts in phase_counts.items()
        },
        "replay_sample_counts": replay_counts,
        "gaze_sources": sorted(
            {int(row["gaze_source_sequence_index"]) for row in episodes}
        ),
        "final_update": updates[-1],
        "integrity_gates": structure_gates,
        "source_artifact_hashes": {
            "training_checkpoint": core._sha256(core.CHECKPOINT),
            "training_decision_npz": core._sha256(core.DECISION_NPZ),
            "training_physical_npz": core._sha256(core.PHYSICAL_NPZ),
            "training_episodes_csv": core._sha256(core.EPISODES_CSV),
            "training_updates_csv": core._sha256(core.TRAINING_CSV),
        },
    }


def _load_learner(config) -> ContinuousTaskFirstSAC:
    checkpoint = torch.load(core.CHECKPOINT, map_location="cpu", weights_only=False)
    learner = ContinuousTaskFirstSAC(
        13,
        action_contract=ActionContract(config.action_profile),
        seed=core.TRAIN_SEED,
        gamma=0.95,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
    )
    state = checkpoint["learner"]
    learner.actor.load_state_dict(state["actor"])
    learner.tracking_critics.load_state_dict(state["tracking_critics"])
    learner.therapeutic_critics.load_state_dict(state["therapeutic_critics"])
    learner.target_tracking_critics.load_state_dict(
        state["target_tracking_critics"]
    )
    learner.target_therapeutic_critics.load_state_dict(
        state["target_therapeutic_critics"]
    )
    learner.log_alpha.data.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    if learner.update_count != core.EXPECTED_UPDATES:
        raise RuntimeError("completed checkpoint does not contain exactly 896 updates")
    return learner


def _save_validated_checkpoint(config, learner, status: str) -> None:
    source = torch.load(core.CHECKPOINT, map_location="cpu", weights_only=False)
    source.update(
        {
            "status": status,
            "parent_training_checkpoint": str(core.CHECKPOINT.resolve()),
            "parent_training_checkpoint_sha256": core._sha256(core.CHECKPOINT),
            "mechanical_resume_runner": str(Path(__file__).resolve()),
            "mechanical_resume_runner_sha256": core._sha256(Path(__file__)),
            "learner": learner.state_dict(),
        }
    )
    torch.save(source, VALIDATED_CHECKPOINT)


def _write_final_inventory(recorder: core.RunRecorder) -> None:
    paths = [
        core.REPORT,
        core.CHECKPOINT,
        VALIDATED_CHECKPOINT,
        core.MANIFEST,
        core.PHYSICAL_NPZ,
        core.PHYSICAL_JSONL,
        core.DECISION_NPZ,
        core.DECISION_JSONL,
        core.EVENTS_CSV,
        core.EPISODES_CSV,
        core.TRAINING_CSV,
        recorder.physical_npz,
        recorder.physical_jsonl,
        recorder.decision_npz,
        recorder.decision_jsonl,
        recorder.events_csv,
        recorder.episodes_csv,
        recorder.training_csv,
    ]
    entries = [
        {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": core._sha256(path),
        }
        for path in paths
        if path.exists()
    ]
    core._write_json(
        FINAL_INVENTORY,
        {
            "training_counts": {
                "physical_rows": 45000,
                "decision_rows": 1800,
                "episode_rows": 36,
                "training_rows": 896,
            },
            "validation_counts": {
                "physical_rows": recorder.physical_count,
                "decision_rows": recorder.decision_count,
                "episode_rows": len(recorder.episodes),
                "event_rows": len(recorder.events),
            },
            "artifacts": entries,
        },
    )


def run() -> dict:
    if core.REPORT.exists() or VALIDATED_CHECKPOINT.exists() or VALIDATION_DIR.exists():
        raise FileExistsError("refusing to overwrite resumed validation artifacts")
    manifest = json.loads(core.MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("status") != "mechanical_failure":
        raise RuntimeError("resume requires the recorded mechanical failure manifest")
    if manifest.get("failure_type") != "IndexError" or manifest.get(
        "failure_message"
    ) != "too many indices for tensor of dimension 2":
        raise RuntimeError("recorded failure does not match the approved mechanical repair")
    training = _recover_training_summary()
    if not all(training["integrity_gates"].values()):
        raise RuntimeError("immutable training artifacts fail reconstruction gates")
    preflight = core.preflight()
    if not preflight["all_passed"]:
        raise RuntimeError("repaired deterministic path failed preflight")

    config = k30._temporary_k30_config()
    learner = _load_learner(config)
    VALIDATION_DIR.mkdir(parents=False, exist_ok=False)
    recorder = core.RunRecorder(root=VALIDATION_DIR)
    started = time.perf_counter()
    try:
        validation = core._evaluate(config, learner, recorder)
        reference = core._paired_reference(validation)
        scientific, stability = core._validation_gates(validation, reference)
        validation_compact = dict(validation)
        validation_compact.pop("full_episodes_runtime_only")
        integrity = {
            "validation_exact_nine_complete_sessions": validation["episode_count"]
            == 9
            and all(
                row["completed_by_time_limit"]
                and row["finite"]
                and not row["numerical_failure"]
                for row in validation["episodes"]
            ),
            "no_validation_robot_force_limit": all(
                row["robot_force_limit_count"] == 0
                for row in validation["episodes"]
            ),
            "validation_provenance_exactly_paired": reference[
                "provenance_exactly_paired"
            ],
            "validation_gaze_sources_isolated": {
                row["gaze_source_sequence_index"] for row in validation["episodes"]
            }.issubset(set(range(48, 57))),
            "validation_full_ordered_trace_complete": all(
                row["decision_count"] == 50 and row["physical_step_count"] == 1250
                for row in validation["episodes"]
            ),
        }
        assert_patient_specific_primary_gates({**integrity, **scientific, **stability})
        passed = all(integrity.values()) and all(scientific.values()) and all(
            stability.values()
        )
        _save_validated_checkpoint(
            config,
            learner,
            "continuous_mechanism_passed" if passed else "scientific_gate_failed",
        )
        report = {
            "project": "V10",
            "created_at": datetime.now().astimezone().isoformat(),
            "status": "passed" if passed else "stopped_scientific_failure",
            "scope": "approved continuous nine-cell mechanism reproduction",
            "mechanical_resume": {
                "training_rerun": False,
                "failure_before_validation_actions": True,
                "repaired_function": "ContinuousTaskFirstSAC._actor_action deterministic log-probability shape",
                "resume_runner": str(Path(__file__).resolve()),
                "resume_runner_sha256": core._sha256(Path(__file__)),
            },
            "contract": str(core.CONTRACT.resolve()),
            "contract_sha256": core._sha256(core.CONTRACT),
            "configuration_revision": core.CONFIGURATION_REVISION,
            "observation_contract": core.OBSERVATION_CONTRACT_VERSION,
            "observation_profile": config.observation_profile,
            "action_contract": core.ACTION_CONTRACT_VERSION,
            "action_profile": config.action_profile,
            "preflight": preflight,
            "training": training,
            "validation": validation_compact,
            "paired_reference": reference,
            "integrity_gates": integrity,
            "scientific_gates": scientific,
            "stability_gates": stability,
            "all_training_gates_passed": True,
            "all_validation_integrity_gates_passed": all(integrity.values()),
            "all_scientific_gates_passed": all(scientific.values()),
            "all_stability_gates_passed": all(stability.values()),
            "all_gates_passed": passed,
            "model_retained_for_deployment": False,
            "training_checkpoint": str(core.CHECKPOINT.resolve()),
            "validated_checkpoint": str(VALIDATED_CHECKPOINT.resolve()),
            "runtime_seconds_validation_resume": float(time.perf_counter() - started),
            "next_step_policy": (
                "design held-out ability and participation generalization"
                if passed
                else "stop; preserve traces; no automatic tuning or scientific rerun"
            ),
        }
        core._write_json(core.REPORT, report)
        manifest["mechanical_failure_history"] = [
            {
                "failure_type": manifest.pop("failure_type"),
                "failure_message": manifest.pop("failure_message"),
                "failure_ended_at": manifest["ended_at"],
                "training_rerun": False,
            }
        ]
        manifest.update(
            {
                "status": report["status"],
                "ended_at": datetime.now().astimezone().isoformat(),
                "all_gates_passed": passed,
                "validation_resume_runner": str(Path(__file__).resolve()),
                "validation_resume_runner_sha256": core._sha256(Path(__file__)),
            }
        )
        core._write_json(core.MANIFEST, manifest)
        return report
    finally:
        recorder.close()
        _write_final_inventory(recorder)


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "status": report["status"],
                "all_gates_passed": report["all_gates_passed"],
                "failed_integrity_gates": [
                    name
                    for name, passed in report["integrity_gates"].items()
                    if not passed
                ],
                "failed_scientific_gates": [
                    name
                    for name, passed in report["scientific_gates"].items()
                    if not passed
                ],
                "failed_stability_gates": [
                    name
                    for name, passed in report["stability_gates"].items()
                    if not passed
                ],
                "report": str(core.REPORT),
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
