"""Read-only timing and gaze-opportunity audit for faster V10 outer loops."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_candidates.continuous_task_first import TaskMode
from v10_candidates.continuous_task_first_sac import ContinuousOrderedHistory
from v10_candidates.device_continuous_task_first_sac import (
    DeviceContinuousTaskFirstSAC,
)
from v10_policy.real_robot_outer_bridge_0811 import CalibratedRealRobotImpedanceMap


A_CHECKPOINT = ROOT / "reports" / "E6_V10_FINAL_K30_K60_MULTIMODAL_A" / "final_policy.checkpoint.pt"
B_CHECKPOINT = ROOT / "reports" / "E7_V10_FINAL_K30_K60_NO_GAZE_B" / "final_policy.checkpoint.pt"
GAZE_AUDIT = ROOT / "reports" / "E6_V10_FINAL_K30_K60_MULTIMODAL_A" / "gaze_decision_window.json"
OUTPUT = ROOT / "reports" / "V10_OUTER_FREQUENCY_FEASIBILITY_20260813.json"
ACTION_PROFILE = "k_coupled_d_fixed_m_dk_m080_p120"
FREQUENCIES_HZ = (2, 10, 20, 25)
PHYSICAL_HZ = 50


def _percentile(values_ms: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values_ms, dtype=np.float64), q))


def _load_learner(checkpoint_path: Path, *, device: str) -> tuple[DeviceContinuousTaskFirstSAC, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["learner"]
    observation_dimensions = {
        "global_target_task_local_interaction_robot_force_gaze_applied_k": 13,
        "global_target_task_local_interaction_robot_force_applied_k": 12,
    }
    try:
        observation_dimension = observation_dimensions[checkpoint["observation_profile"]]
    except KeyError as error:
        raise ValueError("checkpoint has an unsupported observation profile") from error
    learner = DeviceContinuousTaskFirstSAC(
        observation_dimension,
        action_contract=ActionContract(ACTION_PROFILE),
        seed=int(checkpoint["seeds"]["training"]),
        gamma=float(state["gamma"]),
        tau=float(state["tau"]),
        initial_alpha=float(torch.exp(state["log_alpha"]).item()),
        target_entropy=float(state["target_entropy"]),
        hidden_dim=48,
        device=device,
    )
    learner.load_inference_state(state)
    return learner, observation_dimension


def _synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _benchmark(
    checkpoint_path: Path,
    *,
    condition: str,
    device: str,
    history_steps: int,
    decision_period_seconds: float,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    learner, observation_dimension = _load_learner(checkpoint_path, device=device)
    rng = np.random.default_rng(20260813 + history_steps + observation_dimension)
    history = ContinuousOrderedHistory(observation_dimension, history_steps)
    action_contract = ActionContract(ACTION_PROFILE)
    impedance_map = CalibratedRealRobotImpedanceMap()
    for _ in range(history_steps):
        history.append(
            rng.normal(0.0, 0.35, size=observation_dimension).astype(np.float32),
            float(rng.uniform(-0.5, 0.5)),
        )
    modes = (TaskMode.RECOVERY, TaskMode.CONFIRM, TaskMode.THERAPY)
    current_residual = 0.0

    def invoke(index: int) -> None:
        nonlocal current_residual
        history.append(
            rng.normal(0.0, 0.35, size=observation_dimension).astype(np.float32),
            float(action_contract.residual_to_normalized([current_residual])[0]),
        )
        policy = learner.decide(
            *history.snapshot(),
            mode=modes[index % len(modes)],
            current_applied_residual=current_residual,
            deterministic=True,
        )
        processed = action_contract.process(
            [policy.selected_residual_target],
            previous_action=[current_residual],
            dt_seconds=decision_period_seconds,
        )
        current_residual = float(processed.applied[0])
        action_contract.residual_to_normalized([current_residual])
        impedance_map.residual_to_parameters(current_residual)

    for index in range(warmup):
        invoke(index)
    _synchronize(device)

    latencies_ms: list[float] = []
    for index in range(iterations):
        _synchronize(device)
        started = time.perf_counter_ns()
        invoke(index)
        _synchronize(device)
        latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

    return {
        "condition": condition,
        "device": device,
        "observation_dimension": observation_dimension,
        "history_steps": history_steps,
        "decision_period_seconds": decision_period_seconds,
        "iterations": iterations,
        "latency_ms": {
            "mean": float(statistics.fmean(latencies_ms)),
            "median": _percentile(latencies_ms, 50),
            "p95": _percentile(latencies_ms, 95),
            "p99": _percentile(latencies_ms, 99),
            "maximum": float(max(latencies_ms)),
        },
    }


def _next_periodic_decision_latency(event_seconds: float, frequency_hz: int) -> float:
    period = 1.0 / float(frequency_hz)
    quotient = event_seconds / period
    next_index = math.ceil(quotient - 1e-10)
    return max(0.0, next_index * period - event_seconds)


def _gaze_opportunities() -> dict[str, Any]:
    payload = json.loads(GAZE_AUDIT.read_text(encoding="utf-8"))
    events = payload["events"]
    maintenance = [
        event for event in events if event["selection_mode"] == "qualified_continuous_actor"
    ]
    result: dict[str, Any] = {"maintenance_event_count": len(maintenance), "frequencies": {}}
    for frequency in FREQUENCIES_HZ:
        latencies = [
            _next_periodic_decision_latency(float(event["gaze_onset_seconds"]), frequency)
            for event in maintenance
        ]
        result["frequencies"][str(frequency)] = {
            "period_seconds": 1.0 / frequency,
            "latency_to_next_decision_seconds": {
                "median": float(np.median(latencies)),
                "p95": float(np.percentile(latencies, 95)),
                "maximum": float(max(latencies)),
            },
            "within_0_08_seconds": int(sum(value <= 0.08 + 1e-12 for value in latencies)),
            "within_0_12_seconds": int(sum(value <= 0.12 + 1e-12 for value in latencies)),
            "fraction_within_0_08_seconds": float(np.mean(np.asarray(latencies) <= 0.08 + 1e-12)),
        }
    return result


def _scheduler_alignment() -> dict[str, Any]:
    result: dict[str, Any] = {}
    physical_dt = 1.0 / PHYSICAL_HZ
    timestamps = np.arange(0.0, 10.0 + physical_dt / 2.0, physical_dt)
    for frequency in FREQUENCIES_HZ:
        period = 1.0 / frequency
        exact_steps = PHYSICAL_HZ / frequency
        emitted: list[float] = []
        next_time: float | None = None
        for timestamp in timestamps:
            if next_time is None or timestamp + 1e-12 >= next_time:
                emitted.append(float(timestamp))
                # This mirrors the current bridge: next deadline is based on
                # the sample that emitted, rather than an absolute phase.
                next_time = float(timestamp + period)
        intervals = np.diff(np.asarray(emitted, dtype=np.float64))
        result[str(frequency)] = {
            "requested_period_seconds": period,
            "physical_steps_per_decision": exact_steps,
            "integer_step_alignment": bool(float(exact_steps).is_integer()),
            "current_bridge_emitted_decisions_over_10s": len(emitted) - 1,
            "current_bridge_effective_frequency_hz": float((len(emitted) - 1) / (emitted[-1] - emitted[0])),
            "current_bridge_interval_seconds_unique": sorted(
                float(value) for value in np.unique(np.round(intervals, 12))
            ),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--history-steps", type=int, nargs="+")
    args = parser.parse_args()
    if args.warmup < 1 or args.iterations < 10:
        raise ValueError("warmup must be positive and iterations at least 10")
    if args.torch_threads is not None:
        if args.torch_threads < 1:
            raise ValueError("torch threads must be positive")
        torch.set_num_threads(args.torch_threads)

    devices = ["cpu"]
    if torch.cuda.is_available() and not args.cpu_only:
        devices.append("cuda")
    histories = tuple(args.history_steps or (8, 40, 100))
    timing: list[dict[str, Any]] = []
    for condition, checkpoint in (("A", A_CHECKPOINT), ("B", B_CHECKPOINT)):
        for device in devices:
            for history_steps in histories:
                decision_period = 0.5 if history_steps == 8 else 4.0 / history_steps
                timing.append(
                    _benchmark(
                        checkpoint,
                        condition=condition,
                        device=device,
                        history_steps=history_steps,
                        decision_period_seconds=decision_period,
                        warmup=args.warmup,
                        iterations=args.iterations,
                    )
                )

    cpu_worst_p99: dict[str, float | None] = {}
    for frequency, history_steps in ((10, 40), (25, 100)):
        rows = [
            row for row in timing
            if row["device"] == "cpu" and row["history_steps"] == history_steps
        ]
        cpu_worst_p99[str(frequency)] = (
            max(row["latency_ms"]["p99"] for row in rows) if rows else None
        )

    result = {
        "project": "V10",
        "scope": "read-only complete policy decision compute and timing feasibility",
        "network_update": False,
        "simulation_run": False,
        "robot_run": False,
        "system": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "timing": timing,
        "deadline_assessment": {
            "10_hz_preserve_4s_history": None if cpu_worst_p99["10"] is None else {
                "budget_ms": 100.0,
                "worst_ab_cpu_p99_ms": cpu_worst_p99["10"],
                "compute_pass": cpu_worst_p99["10"] < 100.0,
            },
            "25_hz_preserve_4s_history": None if cpu_worst_p99["25"] is None else {
                "budget_ms": 40.0,
                "worst_ab_cpu_p99_ms": cpu_worst_p99["25"],
                "compute_pass": cpu_worst_p99["25"] < 40.0,
            },
        },
        "gaze_opportunity_from_retained_events": _gaze_opportunities(),
        "current_50hz_scheduler_alignment": _scheduler_alignment(),
        "compatibility_boundary": {
            "old_a_b_valid_at_new_frequency": False,
            "reason": "Changing the decision period changes action hold time, physical history duration, block statistics, discounting, action-rate meaning, and event alignment.",
            "inner_50hz_controller_replacement_required": False,
            "a_b_retraining_required": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
