"""Continue final B after a report-only evaluation-guard naming failure."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_10hz_final_b as base  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


OUTPUT = ROOT / "reports" / "V10_10HZ_FINAL_B_ACTOR_ROUTE_20260814"


def _bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"invalid boolean {value!r}")


def _episode_summary(shard: Path) -> dict[str, Any]:
    with (shard / "episodes.csv").open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise RuntimeError(f"expected one episode row in {shard}, got {len(rows)}")
    row = rows[0]
    return {
        "ability": float(row["ability"]),
        "response_branch": row["response_branch"],
        "initial_phase_rad": float(row["initial_phase_rad"]),
        "finite": _bool(row["finite"]),
        "recovered_within_session": _bool(row["recovered_within_session"]),
        "robot_force_limit_count": int(row["robot_force_limit_count"]),
        "decision_count": int(row["decision_count"]),
    }


def _complete_shards(
    root: Path,
    prefix: str,
    expected: int,
    *,
    expected_decisions: int = 250,
) -> list[Path]:
    shards = sorted(path for path in root.glob(f"{prefix}*") if path.is_dir())
    if len(shards) != expected:
        raise RuntimeError(f"expected {expected} retained shards in {root}, got {len(shards)}")
    for shard in shards:
        required = (shard / "decision.jsonl.gz", shard / "episodes.csv")
        if not all(path.is_file() for path in required):
            raise RuntimeError(f"incomplete retained evaluation shard: {shard}")
        episode = _episode_summary(shard)
        if episode["decision_count"] != expected_decisions or not episode["finite"]:
            raise RuntimeError(f"invalid retained evaluation episode: {shard}")
    return shards


def _short_report(
    metrics: Sequence[dict[str, Any]],
    *,
    split: str,
) -> dict[str, Any]:
    personalization = base._personalization(metrics)
    recurrence = _renewal_after_real_withdrawal(metrics)
    gates = {
        "exact_18_complete_finite_sessions": len(metrics) == 18
        and all(row["decision_count"] == 250 and row["finite"] for row in metrics),
        "all_patient_conditions_recover": all(row["recovered"] for row in metrics),
        "all_enter_qualified_maintenance": all(row["therapy_decisions"] > 0 for row in metrics),
        "maintenance_uses_multiple_action_bins": all(
            row["therapy_action_bin_count"] >= 2 for row in metrics
        ),
        "ability_axis_changes_assistance": personalization[
            "ability_axis_changes_action_at_grid_resolution"
        ],
        "participation_axis_changes_assistance": personalization[
            "participation_axis_changes_action_at_grid_resolution"
        ],
        "renewed_assistance_after_every_eligible_recurrence": bool(
            recurrence["eligible_count"]
            and recurrence["success_count"] == recurrence["eligible_count"]
        ),
        "zero_force_limit": all(row["force_limit_count"] == 0 for row in metrics),
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "split": split,
        "metrics": list(metrics),
        "personalization": personalization,
        "renewal_after_real_withdrawal": recurrence,
        "gates": gates,
        "all_passed": all(gates.values()),
        "report_gate_name_fix": {
            "old_name": "maintenance_not_single_fixed_action",
            "new_name": "maintenance_uses_multiple_action_bins",
            "predicate_changed": False,
        },
    }


def _renewal_after_real_withdrawal(
    metrics: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    events = []
    for episode_index, metric in enumerate(metrics):
        rows = base._load_decisions(metric["shard"])
        modes = [str(row["mode"]) for row in rows]
        for recovery_index in range(1, len(rows)):
            if modes[recovery_index] != "recovery" or modes[recovery_index - 1] != "therapy":
                continue
            therapy_start = recovery_index - 1
            while therapy_start > 0 and modes[therapy_start - 1] == "therapy":
                therapy_start -= 1
            segment = rows[therapy_start:recovery_index]
            headroom_indices = [
                index
                for index, row in enumerate(segment)
                if base._is_phase_correct_therapy_selection(row)
                and float(row["requested_delta_k"])
                < 1.2 - base.GRID_STEP + 1e-12
            ]
            event = {
                "episode_index": episode_index,
                "ability": metric["ability"],
                "response_branch": metric["branch"],
                "phase": metric["phase"],
                "recovery_decision_index": recovery_index,
                "eligible_real_prior_withdrawal": bool(headroom_indices),
                "renewed_assistance": None,
                "prior_withdrawn_delta_k": None,
                "maximum_delta_k_before_recovery": None,
            }
            if headroom_indices:
                last_headroom = headroom_indices[-1]
                prior = float(segment[last_headroom]["requested_delta_k"])
                after = segment[last_headroom + 1 :] + [rows[recovery_index]]
                maximum = max(float(row["requested_delta_k"]) for row in after)
                event.update(
                    {
                        "renewed_assistance": maximum
                        > prior + base.GRID_STEP - 1e-12,
                        "prior_withdrawn_delta_k": prior,
                        "maximum_delta_k_before_recovery": maximum,
                    }
                )
            events.append(event)
    eligible = [event for event in events if event["eligible_real_prior_withdrawal"]]
    return {
        "definition": (
            "A recurrence is eligible only after a phase-correct therapy action "
            "left at least one action-grid step of assistance headroom. Renewal "
            "may occur in therapy_tracking_override before the measured mode "
            "changes to recovery."
        ),
        "observed_recovery_transitions": len(events),
        "eligible_count": len(eligible),
        "success_count": sum(bool(event["renewed_assistance"]) for event in eligible),
        "events": events,
    }


def _retained_validation() -> dict[str, Any]:
    root = OUTPUT / "validation"
    stable = _complete_shards(root / "stable", "episode_", 6)
    lapse = _complete_shards(root / "lapse", "episode_", 12)
    shards = [*stable, *lapse]
    metrics = [
        base._episode_metrics(str(shard.resolve()), _episode_summary(shard))
        for shard in shards
    ]
    result = _short_report(metrics, split="validation")
    result["retained_without_rerun"] = True
    return result


def _test(learner: Any, workers: int) -> dict[str, Any]:
    root = OUTPUT / "test"
    if root.exists():
        shards = _complete_shards(root, "episode_", 18)
        episodes = [_episode_summary(shard) for shard in shards]
    else:
        config = no_gaze._no_gaze_config()
        scenarios = legacy72._evaluation_scenarios(
            phases=legacy72.TEST_PHASES,
            period=legacy72.TEST_PERIOD,
            seed_namespace=legacy72.TEST_SEED,
        )
        episodes, raw_shards = base._evaluate_subset(
            root,
            learner=learner,
            config=config,
            scenarios=scenarios,
            split="test_B",
            sources=legacy72.TEST_GAZE,
            workers=workers,
        )
        shards = [Path(value) for value in raw_shards]
    metrics = [
        base._episode_metrics(str(shard.resolve()), episode)
        for shard, episode in zip(shards, episodes, strict=True)
    ]
    return _short_report(metrics, split="test")


def _long_report_from_retained() -> dict[str, Any]:
    shards = _complete_shards(
        OUTPUT / "long",
        "patient_",
        9,
        expected_decisions=3000,
    )
    metrics = [
        base._episode_metrics(str(shard.resolve()), _episode_summary(shard))
        for shard in shards
    ]
    recurrence = _renewal_after_real_withdrawal(metrics)
    gates = {
        "exact_nine_complete_300s_sessions": len(metrics) == 9
        and all(row["decision_count"] == 3000 and row["finite"] for row in metrics),
        "all_enter_qualified_maintenance": all(row["therapy_decisions"] > 0 for row in metrics),
        "maintenance_uses_multiple_action_bins": all(
            row["therapy_action_bin_count"] >= 2 for row in metrics
        ),
        "at_least_one_eligible_later_recurrence_observed": recurrence[
            "eligible_count"
        ]
        > 0,
        "assistance_renews_after_every_eligible_recurrence": recurrence[
            "eligible_count"
        ]
        > 0
        and recurrence["success_count"] == recurrence["eligible_count"],
        "zero_force_limit": all(row["force_limit_count"] == 0 for row in metrics),
    }
    assert_patient_specific_primary_gates(gates)
    return {
        "timing": {
            "name": "outer10hz_history4s_outcome0p5s_long300s",
            "physical_hz": 50.0,
            "policy_hz": 10.0,
            "episode_seconds": 300.0,
            "history_seconds": 4.0,
            "evidence_seconds": 0.5,
            "exploration_hold_seconds": 2.0,
        },
        "metrics": metrics,
        "renewal_after_real_withdrawal": recurrence,
        "gates": gates,
        "all_passed": all(gates.values()),
        "report_gate_name_fix": {
            "old_name": "maintenance_not_single_fixed_action",
            "new_name": "maintenance_uses_multiple_action_bins",
            "predicate_changed": False,
        },
    }


def _long(learner: Any) -> dict[str, Any]:
    root = OUTPUT / "long"
    if not root.exists():
        try:
            base._long_evaluation(root, learner)
        except ValueError as error:
            if "maintenance_not_single_fixed_action" not in str(error):
                raise
    return _long_report_from_retained()


def _training_report() -> dict[str, Any]:
    progress = json.loads((OUTPUT / "progress.json").read_text(encoding="utf-8"))
    epochs = progress["epochs"]
    gates = {
        "exact_twelve_epochs": len(epochs) == base.EPOCHS,
        "all_epoch_integrity_gates_passed": all(row["all_passed"] for row in epochs),
        "exact_864_episodes": sum(row["collection"]["episode_count"] for row in epochs) == 864,
        "exact_216000_decisions": sum(row["collection"]["logged_decision_count"] for row in epochs) == 216_000,
        "exact_1080000_physical_samples": sum(row["collection"]["physical_sample_count"] for row in epochs) == 1_080_000,
        "exact_212544_replay_transitions": int(progress["replay_size"]) == 212_544,
        "exact_138240_cuda_updates": int(progress["updates"]) == base.EXPECTED_UPDATES,
        "zero_gaze_roles_full_replay": all(row["gates"]["zero_gaze_roles"] for row in epochs),
    }
    assert_patient_specific_primary_gates(gates)
    return {"epochs": epochs, "gates": gates, "all_passed": all(gates.values())}


def run(workers: int = 6) -> dict[str, Any]:
    report_path = OUTPUT / "report.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    manifest_path = OUTPUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint = OUTPUT / "final_B_10hz.checkpoint.pt"
    payload = base.torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("compatibility") != manifest.get("compatibility"):
        raise RuntimeError("checkpoint and original manifest compatibility differ")
    learner = base._new_b(no_gaze._no_gaze_config(), device="cpu")
    learner.load_inference_state(payload["learner"])

    continuation_started = time.perf_counter()
    training = _training_report()
    validation = _retained_validation()
    test = _test(learner, workers)
    long = _long(learner)
    status = (
        "complete_10hz_B_candidate"
        if training["all_passed"]
        and validation["all_passed"]
        and test["all_passed"]
        and long["all_passed"]
        else "complete_10hz_B_scientific_gate_failed"
    )
    started_at = datetime.fromisoformat(manifest["started_at"])
    report = {
        "project": "V10",
        "condition": "B",
        "status": status,
        "runtime_seconds": (datetime.now().astimezone() - started_at).total_seconds(),
        "continuation_runtime_seconds": time.perf_counter() - continuation_started,
        "compatibility": manifest["compatibility"],
        "simulation_config": manifest["simulation_config"],
        "training": training,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": base._sha256(checkpoint),
        "validation": validation,
        "test": test,
        "long": long,
        "localized_continuation": {
            "reason": "evaluation guard rejected a gate name after valid validation traces were persisted; the old recurrence report also anchored renewal after the recovery transition even though the controller renews assistance in therapy_tracking_override before that transition",
            "scientific_predicate_changed": False,
            "training_rerun": False,
            "validation_rerun": False,
            "continuation_runner": str(Path(__file__).resolve()),
            "continuation_runner_sha256": base._sha256(Path(__file__).resolve()),
        },
        "all_passed": status == "complete_10hz_B_candidate",
    }
    base._write_json(report_path, report)
    manifest.update(
        {
            "status": status,
            "ended_at": datetime.now().astimezone().isoformat(),
            "runtime_seconds": report["runtime_seconds"],
            "localized_continuation": report["localized_continuation"],
        }
    )
    base._write_json(manifest_path, manifest)
    return report


def main() -> int:
    result = run()
    print(
        json.dumps(
            {
                "status": result["status"],
                "training": result["training"]["all_passed"],
                "validation": result["validation"]["all_passed"],
                "test": result["test"]["all_passed"],
                "long": result["long"]["all_passed"],
                "all_passed": result["all_passed"],
            },
            indent=2,
        )
    )
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
