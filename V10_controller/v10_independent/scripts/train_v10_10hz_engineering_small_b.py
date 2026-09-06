"""Train and quickly validate the approved 10 Hz engineering-only small B."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_10hz_final_b as final_b  # noqa: E402
import validate_v10_10hz_actor_route_saved_replay as saved_replay  # noqa: E402
from v10_env.approved_simulation import effective_simulation_manifest  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)


CONTRACT = ROOT / "docs" / "V10_10HZ_ENGINEERING_SMALL_B_CONTRACT.md"
SOURCE = saved_replay.SOURCE
OUTPUT = ROOT / "reports" / "V10_10HZ_ENGINEERING_SMALL_B_20260814"
UPDATES = 2_880


def _sha256(path: Path) -> str:
    import hashlib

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
    raise TypeError(type(value).__name__)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _quick_evaluation(output: Path, learner: Any, workers: int) -> dict[str, Any]:
    scenarios = final_b.legacy72._evaluation_scenarios(
        phases=(final_b.legacy72.TEST_PHASES[0],),
        period=final_b.legacy72.TEST_PERIOD,
        seed_namespace=final_b.legacy72.TEST_SEED,
    )
    if len(scenarios) != 9:
        raise RuntimeError(f"expected nine quick-evaluation scenarios, got {len(scenarios)}")
    episodes, shards = final_b._evaluate_subset(
        output,
        learner=learner,
        config=final_b.no_gaze._no_gaze_config(),
        scenarios=scenarios,
        split="engineering_small_B_quick_gate",
        sources=final_b.legacy72.TEST_GAZE,
        workers=workers,
    )
    metrics = [
        final_b._episode_metrics(shard, episode)
        for shard, episode in zip(shards, episodes, strict=True)
    ]
    decisions = [row for shard in shards for row in final_b._load_decisions(shard)]
    therapy = [row for row in decisions if row["mode"] == "therapy"]
    actor = [
        row
        for row in therapy
        if row["selection_mode"] == "qualified_continuous_actor"
    ]
    recovery = [
        row
        for row in decisions
        if row["selection_mode"]
        in ("measured_recovery", "therapy_tracking_override")
    ]
    actor_actions = np.asarray(
        [float(row["requested_delta_k"]) for row in actor], dtype=np.float64
    )
    recovery_actions = np.asarray(
        [float(row["requested_delta_k"]) for row in recovery], dtype=np.float64
    )
    branch_counts = Counter(row["selection_mode"] for row in decisions)
    gates = {
        "exact_nine_complete_finite_sessions": len(metrics) == 9
        and all(row["decision_count"] == 250 and row["finite"] for row in metrics),
        "all_patient_conditions_recover": all(row["recovered"] for row in metrics),
        "all_enter_qualified_therapy": all(row["therapy_decisions"] > 0 for row in metrics),
        "all_use_ordinary_actor_therapy": all(
            row["selection_modes"].get("qualified_continuous_actor", 0) > 0
            for row in metrics
        ),
        "ordinary_actor_does_not_exactly_saturate": bool(actor_actions.size)
        and not bool(np.any(np.isclose(actor_actions, 1.2, atol=1e-12, rtol=0.0))),
        "recovery_retains_upper_authority": bool(recovery_actions.size)
        and bool(np.any(np.isclose(recovery_actions, 1.2, atol=1e-12, rtol=0.0))),
        "zero_force_limit": all(row["force_limit_count"] == 0 for row in metrics),
    }
    return {
        "scenario_count": len(scenarios),
        "metrics": metrics,
        "selection_branch_counts": dict(branch_counts),
        "ordinary_actor_action": {
            "count": int(actor_actions.size),
            "mean_delta_k": float(np.mean(actor_actions)),
            "median_delta_k": float(np.median(actor_actions)),
            "minimum_delta_k": float(np.min(actor_actions)),
            "maximum_delta_k": float(np.max(actor_actions)),
        },
        "recovery_action": {
            "count": int(recovery_actions.size),
            "mean_delta_k": float(np.mean(recovery_actions)),
            "maximum_delta_k_fraction": float(np.mean(np.isclose(recovery_actions, 1.2))),
        },
        "gates": gates,
        "all_passed": all(gates.values()),
    }


def run(output: Path, workers: int) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    output.mkdir(parents=True)
    started = time.perf_counter()
    source_state = torch.load(SOURCE, map_location="cpu", weights_only=False)
    replay = saved_replay._first_epoch_replay(source_state)
    if replay.counts_by_role()["gaze_actionable"] or replay.counts_by_role()["gaze_consequence"]:
        raise RuntimeError("engineering B replay contains a gaze role")
    learner = final_b._new_b(final_b.no_gaze._no_gaze_config(), device="cuda")
    snapshots = []
    for update_index in range(1, UPDATES + 1):
        update = learner.update(replay.sample_equal(1))
        if not update.all_finite:
            raise RuntimeError(f"non-finite update at {update_index}")
        if update_index in (1, 480, 960, 1440, 1920, 2400, UPDATES):
            snapshots.append({"update": update_index, **asdict(update)})

    config = final_b.no_gaze._no_gaze_config()
    checkpoint = output / "engineering_small_B_10hz.checkpoint.pt"
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
            "action_contract_version": ACTION_CONTRACT_VERSION,
            "condition": "B",
            "status": "engineering_small_B_10hz",
            "engineering_only": True,
            "paper_evidence": False,
            "timing": final_b.common.TIMING.manifest(),
            "decision_interval_seconds": 0.1,
            "history_steps": 40,
            "evidence_decisions": 5,
            "observation_dim": 12,
            "observation_profile": config.observation_profile,
            "action_profile": config.action_profile,
            "impedance_parameter_mapping": config.impedance_parameter_mapping,
            "simulation_config": effective_simulation_manifest(config),
            "updates": learner.update_count,
            "learner": learner.state_dict(),
            "seeds": {"training": final_b.legacy72.TRAIN_SEED},
            "source_replay": str(SOURCE.resolve()),
            "source_replay_sha256": "88c05938ac9d6a374a286baf3a9cefbcb9c997938c0d07eb1e0b9b9ef4577f80",
            "source_replay_epoch": 1,
            "source_transition_count": len(replay),
            "contract": str(CONTRACT.resolve()),
            "contract_sha256": _sha256(CONTRACT),
        },
        checkpoint,
    )
    cpu_learner = final_b._new_b(config, device="cpu")
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cpu_learner.load_inference_state(loaded["learner"])
    inference_modules = ("actor", "tracking_critics", "therapeutic_critics")
    checkpoint_roundtrip = all(
        torch.equal(value, getattr(cpu_learner, module).state_dict()[key])
        for module in inference_modules
        for key, value in loaded["learner"][module].items()
    )
    evaluation = _quick_evaluation(output / "quick_evaluation", cpu_learner, workers)
    gates = {
        "source_is_true_no_gaze_B": source_state["condition"] == "B",
        "exact_17712_randomized_transitions": len(replay) == 17_712,
        "exact_72_levels": len(replay.declared_cells) == 72,
        "exact_2880_finite_cuda_updates": learner.update_count == UPDATES,
        "checkpoint_inference_tensor_roundtrip": checkpoint_roundtrip,
        "quick_closed_loop_gate": evaluation["all_passed"],
    }
    status = (
        "engineering_small_B_10hz_ready"
        if all(gates.values())
        else "engineering_small_B_10hz_failed"
    )
    report = {
        "project": "V10",
        "condition": "B",
        "status": status,
        "engineering_only": True,
        "paper_evidence": False,
        "started_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": time.perf_counter() - started,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": _sha256(checkpoint),
        "update_snapshots": snapshots,
        "evaluation": evaluation,
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    _write_json(output / "report.json", report)
    _write_json(
        output / "manifest.json",
        {
            "status": status,
            "engineering_only": True,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": report["checkpoint_sha256"],
            "report": str((output / "report.json").resolve()),
        },
    )
    return report


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    report = run(args.output.resolve(), args.workers)
    print(
        json.dumps(
            {
                "status": report["status"],
                "runtime_seconds": report["runtime_seconds"],
                "checkpoint": report["checkpoint"],
                "checkpoint_sha256": report["checkpoint_sha256"],
                "training_gates": report["gates"],
                "evaluation": report["evaluation"],
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
