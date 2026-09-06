"""Benchmark torch.compile on the active 10 Hz condition-A update path.

Only the recurrent twin-Critic forward modules are compiled.  The replay
order, optimizer, precision, update count, losses, action selection, and
learner topology are unchanged.  This is an engineering benchmark, not formal
training and not a checkpoint-producing run.
"""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_v10_10hz_a_update_optimizers as base  # noqa: E402
import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_env.approved_simulation import assert_approved_simulation_config  # noqa: E402
from v10_policy.evaluation_guard import assert_patient_specific_primary_gates  # noqa: E402


OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_A_UPDATE_COMPILE_BENCHMARK_20260814.json"
WARMUP_UPDATES = 10
TIMED_UPDATES = 120
TOTAL_UPDATES = WARMUP_UPDATES + TIMED_UPDATES
MIN_ACCEPTED_SPEEDUP = 1.10
COMPILE_MODE = "reduce-overhead"
COMPILED_ATTRIBUTES = (
    "tracking_critics",
    "therapeutic_critics",
    "target_tracking_critics",
    "target_therapeutic_critics",
)


def _new_learner() -> Any:
    config = legacy72.approved_simulation_config("A")
    torch.manual_seed(legacy72.TRAIN_SEED)
    torch.cuda.manual_seed_all(legacy72.TRAIN_SEED)
    return stage1._new_learner(config, base.OBSERVATION_DIM, device="cuda")


def _compile_critics(learner: Any) -> None:
    for name in COMPILED_ATTRIBUTES:
        module = getattr(learner, name)
        setattr(
            learner,
            name,
            torch.compile(
                module,
                backend="inductor",
                mode=COMPILE_MODE,
                dynamic=False,
                fullgraph=False,
            ),
        )


def _run(compiled: bool, batches: list[Any]) -> tuple[Any, dict[str, Any]]:
    learner = _new_learner()
    compile_setup_seconds = 0.0
    if compiled:
        started = time.perf_counter()
        _compile_critics(learner)
        compile_setup_seconds = time.perf_counter() - started
    snapshots = []
    timed_started = None
    wall_started = time.perf_counter()
    for index, batch in enumerate(batches):
        if index == WARMUP_UPDATES:
            torch.cuda.synchronize()
            timed_started = time.perf_counter()
        update = learner.update(batch)
        if not update.all_finite:
            raise RuntimeError("compiled" if compiled else "eager" + " update was non-finite")
        if index in {0, WARMUP_UPDATES - 1, len(batches) - 1}:
            snapshots.append({"update_index": index + 1, **asdict(update)})
    torch.cuda.synchronize()
    if timed_started is None:
        raise RuntimeError("timed benchmark never started")
    timed_seconds = time.perf_counter() - timed_started
    wall_seconds = time.perf_counter() - wall_started
    return learner, {
        "execution": "compiled_critics" if compiled else "eager",
        "compile_setup_seconds": compile_setup_seconds,
        "warmup_updates": WARMUP_UPDATES,
        "timed_updates": TIMED_UPDATES,
        "total_update_count": learner.update_count,
        "timed_seconds": timed_seconds,
        "wall_seconds_including_warmup": wall_seconds,
        "updates_per_second": TIMED_UPDATES / timed_seconds,
        "snapshots": snapshots,
    }


def benchmark(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available() or not hasattr(torch, "compile"):
        raise RuntimeError("CUDA and torch.compile are required")
    config = legacy72.approved_simulation_config("A")
    config_check = assert_approved_simulation_config(config, "A")
    if not (
        common.TIMING.policy_hz == 10.0
        and common.TIMING.episode_decisions == 250
        and common.TIMING.replay_decisions == 246
        and common.TIMING.history_steps == base.HISTORY_STEPS
    ):
        raise RuntimeError("refusing retired timing in the 10 Hz compile benchmark")

    batches = [base._batch(2026081420 + index) for index in range(TOTAL_UPDATES)]
    digest = base._batch_digest(batches)
    eager, eager_row = _run(False, batches)
    compile_error = None
    compiled = None
    compiled_row = None
    equivalence = None
    try:
        compiled, compiled_row = _run(True, batches)
        eager_vector = base._parameter_vector(eager)
        compiled_vector = base._parameter_vector(compiled)
        difference = compiled_vector - eager_vector
        eager_probes = base._probes(eager)
        compiled_probes = base._probes(compiled)
        equivalence = {
            "maximum_absolute_parameter_difference": float(torch.max(torch.abs(difference))),
            "relative_parameter_l2_difference": float(
                torch.linalg.vector_norm(difference)
                / torch.clamp(torch.linalg.vector_norm(eager_vector), min=1e-12)
            ),
            "selection_branches_equal": [row["selection_branch"] for row in compiled_probes]
            == [row["selection_branch"] for row in eager_probes],
            "maximum_probe_residual_difference": float(
                max(
                    abs(left["selected_residual"] - right["selected_residual"])
                    for left, right in zip(compiled_probes, eager_probes, strict=True)
                )
            ),
        }
        equivalence["passed"] = bool(
            equivalence["maximum_absolute_parameter_difference"]
            <= base.MAX_ABSOLUTE_PARAMETER_DIFFERENCE
            and equivalence["relative_parameter_l2_difference"]
            <= base.MAX_RELATIVE_PARAMETER_L2_DIFFERENCE
            and equivalence["selection_branches_equal"]
            and equivalence["maximum_probe_residual_difference"] <= 0.025 + 1e-12
        )
        compiled_row["speedup_over_eager"] = (
            compiled_row["updates_per_second"] / eager_row["updates_per_second"]
        )
    except Exception as error:  # The rejected candidate must still leave an audit artifact.
        compile_error = f"{type(error).__name__}: {error}"
        torch._dynamo.reset()

    accepted = bool(
        compiled_row is not None
        and equivalence is not None
        and equivalence["passed"]
        and compiled_row["speedup_over_eager"] >= MIN_ACCEPTED_SPEEDUP
    )
    gates = {
        "approved_A_configuration": config_check["all_passed"],
        "active_ten_hz_250_decision_timing": common.TIMING.episode_decisions == 250,
        "active_246_replay_transitions_per_episode": common.TIMING.replay_decisions == 246,
        "exact_same_ordered_batches": bool(digest),
        "eager_exact_update_count": eager_row["total_update_count"] == TOTAL_UPDATES,
        "eager_finite": all(row["all_finite"] for row in eager_row["snapshots"]),
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "project": "V10",
        "scope": "active 10 Hz condition-A Critic-forward torch.compile benchmark",
        "formal_training": False,
        "simulation_started": False,
        "checkpoint_modified": False,
        "timing": common.TIMING.manifest(),
        "observation_dim": base.OBSERVATION_DIM,
        "batch_size": base.BATCH_SIZE,
        "history_steps": base.HISTORY_STEPS,
        "ordered_batch_sha256": digest,
        "compiled_attributes": list(COMPILED_ATTRIBUTES),
        "compile_mode": COMPILE_MODE,
        "device": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "minimum_accepted_speedup": MIN_ACCEPTED_SPEEDUP,
        "eager": eager_row,
        "compiled": compiled_row,
        "compile_error": compile_error,
        "equivalence": equivalence,
        "acceleration_accepted": accepted,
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
                "eager_updates_per_second": report["eager"]["updates_per_second"],
                "compiled": report["compiled"],
                "compile_error": report["compile_error"],
                "equivalence": report["equivalence"],
                "acceleration_accepted": report["acceleration_accepted"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
