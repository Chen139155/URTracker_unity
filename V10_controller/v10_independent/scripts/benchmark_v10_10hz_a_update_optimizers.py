"""Benchmark optimizer execution for the active 10 Hz condition-A core loop.

This is an isolated engineering benchmark: no simulation, replay mutation,
checkpoint write, or formal training.  Every candidate receives the same
ordered 72x40 batches and the same number of sequential optimizer updates.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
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

import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousTaskFirstBatch,
)
from v10_env.approved_simulation import assert_approved_simulation_config  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_A_UPDATE_OPTIMIZER_BENCHMARK_20260814.json"
OBSERVATION_DIM = 13
BATCH_SIZE = 72
HISTORY_STEPS = 40
WARMUP_UPDATES = 10
TIMED_UPDATES = 120
TOTAL_UPDATES = WARMUP_UPDATES + TIMED_UPDATES
MIN_ACCEPTED_SPEEDUP = 1.10
MAX_ABSOLUTE_PARAMETER_DIFFERENCE = 2.0e-4
MAX_RELATIVE_PARAMETER_L2_DIFFERENCE = 1.0e-4


def _batch(seed: int) -> ContinuousTaskFirstBatch:
    rng = np.random.default_rng(seed)
    observations = rng.normal(0.0, 0.25, size=(BATCH_SIZE, HISTORY_STEPS, OBSERVATION_DIM)).astype(np.float32)
    next_observations = observations + rng.normal(0.0, 0.01, size=observations.shape).astype(np.float32)
    previous_actions = rng.uniform(-1.0, 1.0, size=(BATCH_SIZE, HISTORY_STEPS, 1)).astype(np.float32)
    next_previous = np.roll(previous_actions, -1, axis=1)
    actions = rng.uniform(-1.0, 1.0, size=(BATCH_SIZE, 1)).astype(np.float32)
    next_actions = rng.uniform(-1.0, 1.0, size=(BATCH_SIZE, 1)).astype(np.float32)
    valid = np.ones((BATCH_SIZE, HISTORY_STEPS), dtype=np.float32)
    modes = rng.integers(0, 3, size=BATCH_SIZE, dtype=np.int64)
    next_modes = rng.integers(0, 3, size=BATCH_SIZE, dtype=np.int64)
    return ContinuousTaskFirstBatch(
        observations=observations,
        previous_actions=previous_actions,
        valid=valid,
        actions=actions,
        current_applied_actions=rng.uniform(-1.0, 1.0, size=(BATCH_SIZE, 1)).astype(np.float32),
        next_observations=next_observations,
        next_previous_actions=next_previous,
        next_valid=valid.copy(),
        next_applied_actions=next_actions,
        tracking_signed_margins=rng.normal(-0.1, 0.3, size=BATCH_SIZE).astype(np.float32),
        therapeutic_rewards=rng.normal(0.0, 0.2, size=BATCH_SIZE).astype(np.float32),
        modes=modes,
        next_modes=next_modes,
        terminated=np.zeros(BATCH_SIZE, dtype=np.float32),
        cell_keys=tuple(f"level-{index:02d}" for index in range(BATCH_SIZE)),
    )


def _batch_digest(batches: list[ContinuousTaskFirstBatch]) -> str:
    digest = hashlib.sha256()
    for batch in batches:
        for name in (
            "observations", "previous_actions", "valid", "actions",
            "current_applied_actions", "next_observations",
            "next_previous_actions", "next_valid", "next_applied_actions",
            "tracking_signed_margins", "therapeutic_rewards", "modes",
            "next_modes", "terminated",
        ):
            values = np.ascontiguousarray(getattr(batch, name))
            digest.update(name.encode("utf-8"))
            digest.update(values.dtype.str.encode("ascii"))
            digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
            digest.update(values.tobytes())
    return digest.hexdigest()


def _replace_optimizers(learner: Any, mode: str) -> None:
    if mode not in {"default", "foreach", "fused"}:
        raise ValueError(mode)
    if mode == "default":
        return
    kwargs: dict[str, Any] = {"lr": 3e-4, mode: True}
    learner.actor_optimizer = torch.optim.Adam(learner.actor.parameters(), **kwargs)
    learner.tracking_optimizer = torch.optim.Adam(learner.tracking_critics.parameters(), **kwargs)
    learner.therapeutic_optimizer = torch.optim.Adam(learner.therapeutic_critics.parameters(), **kwargs)
    learner.alpha_optimizer = torch.optim.Adam((learner.log_alpha,), **kwargs)


def _parameter_vector(learner: Any) -> torch.Tensor:
    values = [parameter.detach().float().cpu().reshape(-1) for parameter in learner.networks.parameters()]
    values.extend(
        parameter.detach().float().cpu().reshape(-1)
        for parameter in learner.target_tracking_critics.parameters()
    )
    values.extend(
        parameter.detach().float().cpu().reshape(-1)
        for parameter in learner.target_therapeutic_critics.parameters()
    )
    values.append(learner.log_alpha.detach().float().cpu().reshape(-1))
    return torch.cat(values)


def _probes(learner: Any) -> list[dict[str, Any]]:
    rng = np.random.default_rng(2026081417)
    rows = []
    for index in range(12):
        observations = rng.normal(0.0, 0.2, size=(HISTORY_STEPS, OBSERVATION_DIM)).astype(np.float32)
        observations[:, 0] = rng.uniform(0.0, 1.2, size=HISTORY_STEPS)
        previous = rng.uniform(-1.0, 1.0, size=(HISTORY_STEPS, 1)).astype(np.float32)
        decision = learner.decide(
            observations,
            previous,
            np.ones(HISTORY_STEPS, dtype=np.float32),
            mode=(TaskMode.RECOVERY, TaskMode.CONFIRM, TaskMode.THERAPY)[index % 3],
            current_applied_residual=(-0.4, 0.0, 0.6, 1.0)[index % 4],
            deterministic=True,
        )
        rows.append(
            {
                "selection_branch": decision.selection_branch,
                "selected_residual": float(decision.selected_residual_target),
            }
        )
    return rows


def _run(mode: str, batches: list[ContinuousTaskFirstBatch]) -> tuple[Any, dict[str, Any]]:
    config = legacy72.approved_simulation_config("A")
    torch.manual_seed(legacy72.TRAIN_SEED)
    torch.cuda.manual_seed_all(legacy72.TRAIN_SEED)
    learner = stage1._new_learner(config, OBSERVATION_DIM, device="cuda")
    _replace_optimizers(learner, mode)
    updates = []
    started = None
    for index, batch in enumerate(batches):
        if index == WARMUP_UPDATES:
            torch.cuda.synchronize()
            started = time.perf_counter()
        update = learner.update(batch)
        if not update.all_finite:
            raise RuntimeError(f"{mode} produced a non-finite update")
        if index in {0, WARMUP_UPDATES - 1, len(batches) - 1}:
            updates.append({"update_index": index + 1, **asdict(update)})
    torch.cuda.synchronize()
    if started is None:
        raise RuntimeError("timed benchmark never started")
    seconds = time.perf_counter() - started
    return learner, {
        "optimizer_mode": mode,
        "warmup_updates": WARMUP_UPDATES,
        "timed_updates": TIMED_UPDATES,
        "total_update_count": learner.update_count,
        "timed_seconds": seconds,
        "updates_per_second": TIMED_UPDATES / seconds,
        "snapshots": updates,
    }


def benchmark(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available():
        raise RuntimeError("current 10 Hz acceleration benchmark requires CUDA")
    config = legacy72.approved_simulation_config("A")
    config_check = assert_approved_simulation_config(config, "A")
    if not (
        common.TIMING.policy_hz == 10.0
        and common.TIMING.episode_decisions == 250
        and common.TIMING.replay_decisions == 246
        and common.TIMING.history_steps == HISTORY_STEPS
    ):
        raise RuntimeError("refusing retired timing in the 10 Hz update benchmark")
    batches = [_batch(2026081420 + index) for index in range(TOTAL_UPDATES)]
    digest = _batch_digest(batches)
    learners: dict[str, Any] = {}
    rows: dict[str, dict[str, Any]] = {}
    for mode in ("default", "foreach", "fused"):
        learners[mode], rows[mode] = _run(mode, batches)

    reference_vector = _parameter_vector(learners["default"])
    reference_probes = _probes(learners["default"])
    equivalence = {}
    for mode in ("foreach", "fused"):
        vector = _parameter_vector(learners[mode])
        difference = vector - reference_vector
        candidate_probes = _probes(learners[mode])
        equivalence[mode] = {
            "maximum_absolute_parameter_difference": float(torch.max(torch.abs(difference))),
            "relative_parameter_l2_difference": float(
                torch.linalg.vector_norm(difference)
                / torch.clamp(torch.linalg.vector_norm(reference_vector), min=1e-12)
            ),
            "selection_branches_equal": [row["selection_branch"] for row in candidate_probes]
            == [row["selection_branch"] for row in reference_probes],
            "maximum_probe_residual_difference": float(
                max(
                    abs(left["selected_residual"] - right["selected_residual"])
                    for left, right in zip(candidate_probes, reference_probes, strict=True)
                )
            ),
        }
        equivalence[mode]["passed"] = bool(
            equivalence[mode]["maximum_absolute_parameter_difference"]
            <= MAX_ABSOLUTE_PARAMETER_DIFFERENCE
            and equivalence[mode]["relative_parameter_l2_difference"]
            <= MAX_RELATIVE_PARAMETER_L2_DIFFERENCE
            and equivalence[mode]["selection_branches_equal"]
            and equivalence[mode]["maximum_probe_residual_difference"] <= 0.025 + 1e-12
        )
        rows[mode]["speedup_over_default"] = (
            rows[mode]["updates_per_second"] / rows["default"]["updates_per_second"]
        )
    acceptable = [
        mode
        for mode in ("foreach", "fused")
        if equivalence[mode]["passed"]
        and rows[mode]["speedup_over_default"] >= MIN_ACCEPTED_SPEEDUP
    ]
    selected = max(acceptable, key=lambda mode: rows[mode]["updates_per_second"], default=None)
    gates = {
        "approved_A_configuration": config_check["all_passed"],
        "active_ten_hz_250_decision_timing": common.TIMING.episode_decisions == 250,
        "active_246_replay_transitions_per_episode": common.TIMING.replay_decisions == 246,
        "exact_same_ordered_batches": bool(digest),
        "all_candidates_exact_update_count": all(
            row["total_update_count"] == TOTAL_UPDATES for row in rows.values()
        ),
        "all_candidates_finite": all(
            all(snapshot["all_finite"] for snapshot in row["snapshots"])
            for row in rows.values()
        ),
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "project": "V10",
        "scope": "active 10 Hz condition-A core update optimizer benchmark",
        "formal_training": False,
        "simulation_started": False,
        "checkpoint_modified": False,
        "timing": common.TIMING.manifest(),
        "observation_dim": OBSERVATION_DIM,
        "batch_size": BATCH_SIZE,
        "history_steps": HISTORY_STEPS,
        "ordered_batch_sha256": digest,
        "device": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "predeclared_engineering_tolerances": {
            "minimum_accepted_speedup": MIN_ACCEPTED_SPEEDUP,
            "maximum_absolute_parameter_difference": MAX_ABSOLUTE_PARAMETER_DIFFERENCE,
            "maximum_relative_parameter_l2_difference": MAX_RELATIVE_PARAMETER_L2_DIFFERENCE,
            "maximum_probe_residual_difference": 0.025,
        },
        "results": rows,
        "equivalence": equivalence,
        "selected_optimizer_mode": selected,
        "acceleration_accepted": selected is not None,
        "gates": gates,
        "all_integrity_gates_passed": all(gates.values()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = benchmark(args.output.resolve())
    print(
        json.dumps(
            {
                "results": {
                    name: {
                        "updates_per_second": row["updates_per_second"],
                        "speedup_over_default": row.get("speedup_over_default", 1.0),
                    }
                    for name, row in report["results"].items()
                },
                "equivalence": report["equivalence"],
                "selected_optimizer_mode": report["selected_optimizer_mode"],
                "acceleration_accepted": report["acceleration_accepted"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
