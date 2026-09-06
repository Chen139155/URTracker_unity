"""Design the smallest Stage-5 sim-to-real correction from retained traces.

Read-only: no robot command, simulator step, optimizer update, replay mutation,
or checkpoint modification.  The script reconstructs the simulation-equivalent
robot command from the real inner-loop position, damping, and inertia terms and
replays the frozen A network on the recorded physical trajectory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from v10_bridge.action_contract import ImpedanceParameters
from v10_candidates.continuous_task_first import TaskMode
from v10_candidates.continuous_task_first_sac import ContinuousOrderedHistory
from v10_policy.real_robot_outer_bridge_0811 import RealRobotOuterBridge0811


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data_records"
BASE = "experiment_data_20260812_195649_979579"
CHECKPOINT = (
    ROOT / "models" / "real_robot_abcd_comparison_set"
    / "A_full_multimodal_policy" / "final_policy.checkpoint.pt"
)
OUTPUT = ROOT / "reports" / "STAGE5_SIM_TO_REAL_CORRECTION_DESIGN_0812"

TRAINING_BASE = ImpedanceParameters(
    k=np.full(2, 60.0, dtype=np.float64),
    d=np.full(2, 6.347507777144453, dtype=np.float64),
    m=np.full(2, 0.16787856242045548, dtype=np.float64),
)
FORCE_SCALE_N = 30.0
ERROR_BINS = (
    ("0-5", 0.000, 0.005),
    ("5-10", 0.005, 0.010),
    ("10-15", 0.010, 0.015),
    ("15-20", 0.015, 0.020),
    ("20-30", 0.020, 0.030),
    ("30-40", 0.030, 0.040),
    (">40", 0.040, np.inf),
)


def select_bin(frame: pd.DataFrame, low: float, high: float) -> pd.DataFrame:
    error = frame["outer_block_median_tracking_error_m"]
    if np.isinf(high):
        return frame.loc[error > low]
    if low == 0.0:
        return frame.loc[(error >= low) & (error < high)]
    if high == 0.020:
        return frame.loc[(error >= low) & (error <= high)]
    return frame.loc[(error > low) & (error <= high)]


def simulation_equivalent_force(
    row: pd.Series,
    raw: dict[str, float],
    bridge: RealRobotOuterBridge0811,
    last_motion: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    current_residual = bridge.impedance_map.stiffness_to_residual(float(row["K_0"]))
    training = bridge.action_contract.map_to_parameters(
        [current_residual], TRAINING_BASE
    )
    real_k = float(row["K_0"])
    real_d = float(row["D_0"])
    real_m = float(row["M_0"])
    position = row[["inner_position_force_x_n", "inner_position_force_y_n"]].to_numpy(float)
    damping = row[["inner_damping_force_x_n", "inner_damping_force_y_n"]].to_numpy(float)
    inertia = row[["inner_inertia_force_x_n", "inner_inertia_force_y_n"]].to_numpy(float)
    equivalent = (
        position * float(training.k[0]) / real_k
        + damping * float(training.d[0]) / real_d
        + inertia * float(training.m[0]) / real_m
    )
    equivalent = np.clip(equivalent, -30.0, 30.0)

    velocity = np.asarray([raw["target_vx_mps"], raw["target_vy_mps"]], dtype=float)
    speed = float(np.linalg.norm(velocity))
    if speed > 1e-8:
        motion = velocity / speed
    elif last_motion is not None:
        motion = last_motion.copy()
    else:
        motion = np.asarray([1.0, 0.0], dtype=float)
    error = np.asarray([raw["error_x_m"], raw["error_y_m"]], dtype=float)
    error_norm = float(np.linalg.norm(error))
    correction = error / error_norm if error_norm > 1e-8 else motion.copy()
    corrected = dict(raw)
    corrected["robot_force_motion_n"] = float(np.dot(equivalent, motion))
    corrected["robot_force_correction_n"] = float(np.dot(equivalent, correction))
    ratios = {
        "position": float(training.k[0]) / real_k,
        "damping": float(training.d[0]) / real_d,
        "inertia": float(training.m[0]) / real_m,
    }
    return equivalent, motion, corrected, ratios


def summarize(frame: pd.DataFrame, prefix: str) -> dict[str, Any]:
    def one(selected: pd.DataFrame) -> dict[str, Any] | None:
        if selected.empty:
            return None
        residual = selected[f"{prefix}_selected_residual"].to_numpy(float)
        actor = selected[f"{prefix}_actor_residual"].to_numpy(float)
        feasible = selected[f"{prefix}_feasible"].to_numpy(bool)
        return {
            "decisions": int(len(selected)),
            "selected_median": float(np.median(residual)),
            "actor_median": float(np.median(actor)),
            "exact_upper_fraction": float(np.mean(np.isclose(residual, 1.20))),
            "actor_feasible_fraction": float(np.mean(feasible)),
            "branches": {
                str(key): int(value)
                for key, value in selected[f"{prefix}_branch"].value_counts().items()
            },
        }

    sustained = frame.loc[frame["task_time_s"] >= 15.0]
    return {
        "qualified_le_20mm": one(
            sustained.loc[sustained["outer_block_median_tracking_error_m"] <= 0.020]
        ),
        "recovery_gt_20mm": one(
            sustained.loc[sustained["outer_block_median_tracking_error_m"] > 0.020]
        ),
        "by_error_mm": {
            label: one(select_bin(sustained, low, high))
            for label, low, high in ERROR_BINS
        },
    }


def main() -> None:
    trace = pd.read_csv(DATA / f"{BASE}_decision_trace.csv")
    trace = trace.loc[trace["stage_id"] == 1].copy().reset_index(drop=True)
    trace["task_time_s"] = (
        trace["python_monotonic_time_s"] - trace["python_monotonic_time_s"].iloc[0]
    )
    manifest = json.loads(
        (DATA / f"{BASE}_manifest.json").read_text(encoding="utf-8")
    )
    bridge = RealRobotOuterBridge0811(
        condition="A",
        task_center_xy_m=manifest["task_center_xy_m"],
        task_radius_m=0.08,
        a_checkpoint=CHECKPOINT,
    )

    original_history = ContinuousOrderedHistory(13, 8)
    recursive_history = ContinuousOrderedHistory(13, 8)
    recursive_current_normalized = 0.0
    last_motion: np.ndarray | None = None
    rows: list[dict[str, Any]] = []
    ratio_rows: list[dict[str, float]] = []

    for _, row in trace.iterrows():
        raw = json.loads(row["outer_raw_observation_json"])
        equivalent, last_motion, corrected_raw, ratios = simulation_equivalent_force(
            row, raw, bridge, last_motion
        )
        ratio_rows.append(ratios)

        recorded_normalized = float(raw["current_delta_k_norm"])
        corrected_recorded = dict(corrected_raw)
        original_observation = bridge.observation_contract.normalize(corrected_recorded)
        original_history.append(original_observation, recorded_normalized)
        original_decision = bridge.learner.decide(
            *original_history.snapshot(),
            mode=TaskMode(str(row["outer_task_mode"])),
            current_applied_residual=float(
                bridge.action_contract.normalized_to_residual([recorded_normalized])[0]
            ),
            deterministic=True,
        )

        corrected_recursive = dict(corrected_raw)
        corrected_recursive["current_delta_k_norm"] = recursive_current_normalized
        recursive_observation = bridge.observation_contract.normalize(corrected_recursive)
        recursive_history.append(recursive_observation, recursive_current_normalized)
        recursive_decision = bridge.learner.decide(
            *recursive_history.snapshot(),
            mode=TaskMode(str(row["outer_task_mode"])),
            current_applied_residual=float(
                bridge.action_contract.normalized_to_residual(
                    [recursive_current_normalized]
                )[0]
            ),
            deterministic=True,
        )
        recursive_current_normalized = float(
            bridge.action_contract.residual_to_normalized(
                [recursive_decision.selected_residual_target]
            )[0]
        )

        rows.append({
            "task_time_s": float(row["task_time_s"]),
            "outer_block_median_tracking_error_m": float(
                row["outer_block_median_tracking_error_m"]
            ),
            "equivalent_force_x_n": float(equivalent[0]),
            "equivalent_force_y_n": float(equivalent[1]),
            "corrected_recorded_selected_residual": float(
                original_decision.selected_residual_target
            ),
            "corrected_recorded_actor_residual": float(
                original_decision.actor_residual_target
            ),
            "corrected_recorded_feasible": bool(
                original_decision.actor_proposal_feasible
            ),
            "corrected_recorded_branch": original_decision.selection_branch,
            "corrected_recursive_selected_residual": float(
                recursive_decision.selected_residual_target
            ),
            "corrected_recursive_actor_residual": float(
                recursive_decision.actor_residual_target
            ),
            "corrected_recursive_feasible": bool(
                recursive_decision.actor_proposal_feasible
            ),
            "corrected_recursive_branch": recursive_decision.selection_branch,
        })

    replay = pd.DataFrame(rows)
    ratios = pd.DataFrame(ratio_rows)
    equivalent_norm = np.linalg.norm(
        replay[["equivalent_force_x_n", "equivalent_force_y_n"]].to_numpy(float),
        axis=1,
    )
    report = {
        "analysis_id": "stage5-sim-to-real-correction-design-0812",
        "artifact_role": "read-only correction design and fixed-trajectory replay",
        "source_artifact": str(DATA / BASE),
        "no_robot_run": True,
        "no_simulator_step": True,
        "no_training_or_checkpoint_change": True,
        "correction_definition": {
            "position": "F_position_real * K_training(delta_k) / K_real(delta_k)",
            "damping": "F_damping_real * D_training(delta_k) / D_real(delta_k)",
            "inertia": "F_inertia_real * M_training / M_real",
            "sum": "simulation-equivalent pre-limit robot command, clipped only to the existing simulation 30 N axis envelope",
            "training_base": {
                "K_N_per_m": 60.0,
                "D_N_s_per_m": 6.347507777144453,
                "M_kg": 0.16787856242045548,
            },
        },
        "component_scale_ratios": {
            column: {
                "minimum": float(ratios[column].min()),
                "median": float(ratios[column].median()),
                "maximum": float(ratios[column].max()),
            }
            for column in ratios
        },
        "equivalent_force_norm_N": {
            "median": float(np.median(equivalent_norm)),
            "p95": float(np.quantile(equivalent_norm, 0.95)),
            "maximum": float(np.max(equivalent_norm)),
        },
        "corrected_force_with_recorded_action_history": summarize(
            replay, "corrected_recorded"
        ),
        "corrected_force_with_recursive_action_feedback": summarize(
            replay, "corrected_recursive"
        ),
        "scientific_boundary": (
            "This fixed-trajectory replay diagnoses network input/action recursion only. "
            "It cannot prove physical recovery because the retained kinematics were generated "
            "under the original active-A commands."
        ),
    }
    OUTPUT.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    replay.to_csv(OUTPUT.with_suffix(".csv"), index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
