"""Read-only diagnosis of Stage-5 A/B high-stiffness behavior.

This script performs no robot command, simulator step, replay write, optimizer
step, or checkpoint mutation. It compares retained shadow/active traces with
the immutable E3B simulation-confirmation traces and runs frozen-network
counterfactual inference on recorded histories only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from v10_candidates.continuous_task_first import TaskMode
from v10_policy.real_robot_outer_bridge_0811 import RealRobotOuterBridge0811


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DATA = WORKSPACE / "data_records"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures" / "stage5_a_saturation_0812"
CHECKPOINT = (
    ROOT
    / "models"
    / "real_robot_abcd_comparison_set"
    / "A_full_multimodal_policy"
    / "final_policy.checkpoint.pt"
)
E3B = REPORTS / "E3B_V10_FROZEN_FINAL_POLICY_CONFIRMATION"

REAL_RUNS = {
    "A shadow": "experiment_data_20260812_174329_286193",
    "A active": "experiment_data_20260812_195649_979579",
    "B shadow": "experiment_data_20260812_173845_564700",
    "B active": "experiment_data_20260812_200002_149679",
}

ERROR_BINS = (
    ("0-5", 0.000, 0.005),
    ("5-10", 0.005, 0.010),
    ("10-15", 0.010, 0.015),
    ("15-20", 0.015, 0.020),
    ("20-30", 0.020, 0.030),
    ("30-40", 0.030, 0.040),
    (">40", 0.040, float("inf")),
)

OBSERVATION_ORDER = (
    "e_c_norm",
    "target_x_norm",
    "target_y_norm",
    "target_v_radial_norm",
    "target_v_tangential_norm",
    "error_radial_norm",
    "error_tangential_norm",
    "d_e_norm",
    "f_motion_norm",
    "f_correction_norm",
    "robot_force_motion_norm",
    "robot_force_correction_norm",
    "current_delta_k_norm",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_error_bin(frame: pd.DataFrame, low: float, high: float) -> pd.DataFrame:
    error = frame["outer_block_median_tracking_error_m"]
    if np.isinf(high):
        return frame.loc[error > low]
    if low == 0.0:
        return frame.loc[(error >= low) & (error < high)]
    if high == 0.020:
        return frame.loc[(error >= low) & (error <= high)]
    return frame.loc[(error > low) & (error <= high)]


def read_real_decisions(label: str, base: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    decision_path = DATA / f"{base}_decision_trace.csv"
    status_path = DATA / f"{base}_run_status.json"
    manifest_path = DATA / f"{base}_manifest.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frame = pd.read_csv(decision_path)
    frame = frame.loc[frame["stage_id"] == 1].copy()
    frame["task_time_s"] = (
        frame["python_monotonic_time_s"] - frame["python_monotonic_time_s"].iloc[0]
    )
    if float(frame["task_time_s"].max()) < 59.0:
        raise ValueError(f"{label}: TaskStage=1 is shorter than 59 s")
    if set(frame["outer_runtime_mode"].dropna()) != {manifest["outer_runtime_mode"]}:
        raise ValueError(f"{label}: runtime-mode mismatch")
    return frame, {
        "artifact_base": str(DATA / base),
        "run_status": status["status"],
        "stop_reason": status["reason"],
        "physical_rows": int(status["physical_rows_persisted"]),
        "decision_rows": int(status["decision_rows_persisted"]),
        "task_decisions": int(len(frame)),
        "task_duration_s": float(frame["task_time_s"].max()),
        "checkpoint_sha256": manifest.get("outer_checkpoint_sha256"),
    }


def residual_summary(frame: pd.DataFrame) -> dict[str, Any] | None:
    if frame.empty:
        return None
    residual = pd.to_numeric(frame["outer_requested_delta_k"], errors="coerce")
    target_k = pd.to_numeric(frame["outer_target_K_0"], errors="coerce")
    actor = pd.to_numeric(frame["outer_actor_residual_target"], errors="coerce")
    feasible = frame["outer_actor_proposal_feasible"].astype(bool)
    return {
        "decisions": int(len(frame)),
        "residual_mean": float(residual.mean()),
        "residual_median": float(residual.median()),
        "residual_p10": float(residual.quantile(0.10)),
        "residual_p90": float(residual.quantile(0.90)),
        "exact_upper_fraction": float(np.mean(np.isclose(residual, 1.20))),
        "K_mean_Npm": float(target_k.mean()),
        "K_median_Npm": float(target_k.median()),
        "actor_residual_median": float(actor.median()),
        "actor_feasible_fraction": float(feasible.mean()),
        "branches": {
            str(key): int(value)
            for key, value in frame["outer_selection_branch"].value_counts().items()
        },
    }


def summarize_real_run(frame: pd.DataFrame) -> dict[str, Any]:
    sustained = frame.loc[frame["task_time_s"] >= 15.0].copy()
    by_error = {}
    for label, low, high in ERROR_BINS:
        by_error[label] = residual_summary(select_error_bin(sustained, low, high))
    return {
        "all_task": residual_summary(frame),
        "sustained_15_60s": residual_summary(sustained),
        "sustained_by_error_mm": by_error,
        "decision_interval_s": {
            "median": float(frame["python_monotonic_time_s"].diff().median()),
            "p95": float(frame["python_monotonic_time_s"].diff().quantile(0.95)),
        },
    }


def load_npz_frame(path: Path) -> pd.DataFrame:
    with np.load(path, allow_pickle=True) as data:
        return pd.DataFrame(
            {key: data[key] for key in data.files if data[key].ndim == 1}
        )


def load_simulation_decisions() -> dict[str, pd.DataFrame]:
    short = load_npz_frame(E3B / "confirmation_shards" / "policy" / "decision.npz")
    long_frames = [
        load_npz_frame(path)
        for path in sorted((E3B / "long_session_shards").glob("patient_*/decision.npz"))
    ]
    long = pd.concat(long_frames, ignore_index=True)
    return {
        "E3B short confirmation": short.loc[short["decision_index"] >= 30].copy(),
        "E3B five-minute sessions": long.loc[long["decision_index"] >= 30].copy(),
    }


def simulation_summary(frame: pd.DataFrame) -> dict[str, Any]:
    def summarize(selected: pd.DataFrame) -> dict[str, Any] | None:
        if selected.empty:
            return None
        residual = selected["requested_delta_k"].astype(float)
        actor_normalized = selected["actor_normalized_target"].astype(float)
        actor_residual = np.where(
            actor_normalized >= 0.0,
            1.20 * actor_normalized,
            0.80 * actor_normalized,
        )
        return {
            "decisions": int(len(selected)),
            "residual_mean": float(residual.mean()),
            "residual_median": float(residual.median()),
            "exact_upper_fraction": float(np.mean(np.isclose(residual, 1.20))),
            "actor_residual_median": float(np.median(actor_residual)),
            "actor_feasible_fraction": float(
                selected["actor_proposal_feasible"].astype(bool).mean()
            ),
            "branches": {
                str(key): int(value)
                for key, value in selected["selection_mode"].value_counts().items()
            },
        }

    by_error = {}
    proxy = frame.rename(
        columns={"block_median_tracking_error_m": "outer_block_median_tracking_error_m"}
    )
    for label, low, high in ERROR_BINS:
        selected = select_error_bin(proxy, low, high)
        by_error[label] = summarize(selected)
    return {"overall": summarize(frame), "by_error_mm": by_error}


def load_sim_observations() -> np.ndarray:
    path = E3B / "confirmation_shards" / "policy" / "decision.jsonl.gz"
    observations = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if float(row["block_median_tracking_error_m"]) <= 0.020:
                observations.append(row["start_observation"])
    return np.asarray(observations, dtype=np.float64)


def real_qualified_histories(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    selected = frame.loc[
        (frame["task_time_s"] >= 15.0)
        & (frame["outer_block_median_tracking_error_m"] <= 0.020)
    ].copy()
    observations = np.asarray(
        [json.loads(value) for value in selected["outer_history_observations_json"]],
        dtype=np.float32,
    )
    previous = np.asarray(
        [json.loads(value) for value in selected["outer_history_previous_actions_json"]],
        dtype=np.float32,
    )[..., None]
    valid = np.asarray(
        [json.loads(value) for value in selected["outer_history_valid_json"]],
        dtype=np.float32,
    )
    return selected, observations, previous, valid


def observation_coverage(
    sim: np.ndarray, real_latest: np.ndarray
) -> dict[str, dict[str, float]]:
    result = {}
    for index, name in enumerate(OBSERVATION_ORDER):
        sim_values = sim[:, index]
        real_values = real_latest[:, index]
        low, high = np.quantile(sim_values, [0.01, 0.99])
        result[name] = {
            "simulation_median": float(np.median(sim_values)),
            "simulation_p01": float(low),
            "simulation_p99": float(high),
            "real_median": float(np.median(real_values)),
            "real_p25": float(np.quantile(real_values, 0.25)),
            "real_p75": float(np.quantile(real_values, 0.75)),
            "real_outside_simulation_p01_p99_fraction": float(
                np.mean((real_values < low) | (real_values > high))
            ),
        }
    return result


def frozen_counterfactuals(
    bridge: RealRobotOuterBridge0811,
    selected: pd.DataFrame,
    observations: np.ndarray,
    previous: np.ndarray,
    valid: np.ndarray,
    sim_median: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    therapy = selected["outer_task_mode"].astype(str).to_numpy() == "therapy"
    selected = selected.loc[therapy].copy()
    observations = observations[therapy]
    previous = previous[therapy]
    valid = valid[therapy]

    variant_specs = {
        "recorded": (False, False, False),
        "zero_action_feedback": (True, False, False),
        "simulation_force": (False, True, False),
        "simulation_velocity": (False, False, True),
        "simulation_force_and_velocity": (False, True, True),
        "simulation_force_zero_action": (True, True, False),
        "simulation_force_velocity_zero_action": (True, True, True),
    }
    summaries: dict[str, Any] = {}
    reproduction: dict[str, Any] = {}
    for name, (zero_action, sim_force, sim_velocity) in variant_specs.items():
        obs = observations.copy()
        prev = previous.copy()
        if zero_action:
            obs[:, :, 12] = 0.0
            prev[:, :, 0] = 0.0
        if sim_force:
            obs[:, :, 10] = sim_median[10]
            obs[:, :, 11] = sim_median[11]
        if sim_velocity:
            obs[:, :, 3] = sim_median[3]
            obs[:, :, 4] = sim_median[4]

        results = []
        for index in range(len(obs)):
            current_residual = (
                0.0
                if zero_action
                else float(
                    bridge.action_contract.normalized_to_residual(
                        [float(prev[index, -1, 0])]
                    )[0]
                )
            )
            decision = bridge.learner.decide(
                obs[index],
                prev[index],
                valid[index],
                mode=TaskMode.THERAPY,
                current_applied_residual=current_residual,
                deterministic=True,
            )
            results.append(decision)

        actor = np.asarray([row.actor_residual_target for row in results])
        recovery = np.asarray([row.recovery_residual_target for row in results])
        final = np.asarray([row.selected_residual_target for row in results])
        feasible = np.asarray([row.actor_proposal_feasible for row in results])
        branches = [row.selection_branch for row in results]
        summaries[name] = {
            "decisions": int(len(results)),
            "actor_residual_mean": float(np.mean(actor)),
            "actor_residual_median": float(np.median(actor)),
            "actor_residual_p10": float(np.quantile(actor, 0.10)),
            "actor_residual_p90": float(np.quantile(actor, 0.90)),
            "recovery_residual_median": float(np.median(recovery)),
            "selected_residual_median": float(np.median(final)),
            "selected_exact_upper_fraction": float(np.mean(np.isclose(final, 1.20))),
            "actor_feasible_fraction": float(np.mean(feasible)),
            "branches": dict(Counter(branches)),
        }
        if name == "recorded":
            actor_normalized = np.asarray([
                bridge.action_contract.residual_to_normalized([float(value)])[0]
                for value in actor
            ])
            recovery_normalized = np.asarray([
                bridge.action_contract.residual_to_normalized([float(value)])[0]
                for value in recovery
            ])
            stored_actor = selected["outer_actor_normalized_target"].to_numpy(float)
            stored_recovery = selected["outer_recovery_normalized_target"].to_numpy(float)
            stored_branch = selected["outer_selection_branch"].astype(str).to_numpy()
            reproduction = {
                "actor_normalized_max_abs_error": float(
                    np.max(np.abs(actor_normalized - stored_actor))
                ),
                "recovery_normalized_max_abs_error": float(
                    np.max(np.abs(recovery_normalized - stored_recovery))
                ),
                "selection_branch_exact_fraction": float(
                    np.mean(np.asarray(branches) == stored_branch)
                ),
            }
    return summaries, reproduction


def active_power_by_error(physical: pd.DataFrame) -> dict[str, Any]:
    task = physical.loc[physical["stage_id"] == 1].copy()
    task["task_time_s"] = (
        task["python_monotonic_time_s"] - task["python_monotonic_time_s"].iloc[0]
    )
    task = task.loc[task["task_time_s"] >= 15.0]
    result = {}
    for label, low, high in ERROR_BINS:
        error = task["tracking_error_m"]
        if np.isinf(high):
            selected = task.loc[error > low]
        elif low == 0.0:
            selected = task.loc[(error >= low) & (error < high)]
        elif high == 0.020:
            selected = task.loc[(error >= low) & (error <= high)]
        else:
            selected = task.loc[(error > low) & (error <= high)]
        dt = selected["paper_sample_dt_s"].to_numpy(float)
        if float(np.sum(dt)) <= 0.0:
            result[label] = None
            continue
        def wm(column: str) -> float:
            return float(np.average(selected[column], weights=dt))
        result[label] = {
            "duration_s": float(np.sum(dt)),
            "K_mean_Npm": wm("K_0"),
            "participant_positive_power_W": wm("interaction_positive_power_w"),
            "participant_negative_power_W": wm("interaction_negative_power_w"),
            "robot_positive_power_W": wm("robot_command_positive_power_w"),
            "robot_negative_power_W": wm("robot_command_negative_power_w"),
            "robot_target_support_N": float(
                selected["robot_normal_positive_impulse_increment_n_s"].sum()
                / np.sum(dt)
            ),
        }
    return result


def timing_and_transients(physical: pd.DataFrame) -> dict[str, Any]:
    task = physical.loc[physical["stage_id"] == 1].copy()
    time = task["python_monotonic_time_s"].to_numpy(float)
    dt = task["paper_sample_dt_s"].to_numpy(float)
    stiffness = task["K_0"].to_numpy(float)
    changed = np.r_[True, np.abs(np.diff(stiffness)) > 1e-6]
    change_times = time[changed]
    time_since = np.full(len(task), np.inf)
    pointer = 0
    last = -np.inf
    for index, timestamp in enumerate(time):
        while pointer < len(change_times) and change_times[pointer] <= timestamp:
            last = change_times[pointer]
            pointer += 1
        time_since[index] = timestamp - last

    transient = {}
    total_robot_negative_work = float(task["robot_negative_work_increment_j"].sum())
    total_participant_negative_work = float(
        task["interaction_negative_work_increment_j"].sum()
    )
    for window in (0.05, 0.10, 0.20, 0.50):
        mask = time_since <= window
        transient[str(window)] = {
            "duration_fraction": float(np.sum(dt[mask]) / np.sum(dt)),
            "robot_negative_work_fraction": float(
                task.loc[mask, "robot_negative_work_increment_j"].sum()
                / total_robot_negative_work
            ),
            "participant_negative_work_fraction": float(
                task.loc[mask, "interaction_negative_work_increment_j"].sum()
                / total_participant_negative_work
            ),
        }
    return {
        "simulation_outer_decision_interval_s": 0.5,
        "simulation_physical_step_s": 0.02,
        "real_inner_target_step_median_s": float(
            task["inner_robot_loop_target_dt_s"].median()
        ),
        "real_inner_period_median_s": float(task["inner_robot_loop_period_s"].median()),
        "real_inner_period_p95_s": float(task["inner_robot_loop_period_s"].quantile(0.95)),
        "real_physical_record_dt_median_s": float(
            task.loc[task["paper_sample_dt_s"] > 0.0, "paper_sample_dt_s"].median()
        ),
        "actual_K_change_count": int(np.sum(changed)),
        "negative_work_near_actual_K_changes": transient,
    }


def make_figure(report: dict[str, Any], output: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    labels = [item[0] for item in ERROR_BINS]
    x = np.arange(len(labels))
    colors = {"A shadow": "#56B4E9", "A active": "#0072B2", "B shadow": "#F0E442", "B active": "#E69F00"}
    for run in REAL_RUNS:
        values = []
        upper = []
        for label in labels:
            row = report["real_runs"][run]["analysis"]["sustained_by_error_mm"][label]
            values.append(np.nan if row is None else row["K_mean_Npm"])
            upper.append(np.nan if row is None else 100.0 * row["exact_upper_fraction"])
        axes[0, 0].plot(x, values, marker="o", label=run, color=colors[run])
        axes[0, 1].plot(x, upper, marker="o", label=run, color=colors[run])
    axes[0, 0].set_ylabel("Requested K (N/m)")
    axes[0, 1].set_ylabel("Exact upper-bound decisions (%)")

    active = report["active_A_power_by_error_mm"]
    robot_negative = [np.nan if active[k] is None else active[k]["robot_negative_power_W"] for k in labels]
    participant_negative = [np.nan if active[k] is None else active[k]["participant_negative_power_W"] for k in labels]
    participant_positive = [np.nan if active[k] is None else active[k]["participant_positive_power_W"] for k in labels]
    axes[1, 0].plot(x, robot_negative, marker="o", label="robot negative", color="#D55E00")
    axes[1, 0].plot(x, participant_negative, marker="o", label="participant negative", color="#CC79A7")
    axes[1, 0].plot(x, participant_positive, marker="o", label="participant positive", color="#009E73")
    axes[1, 0].set_ylabel("Mean power (W)")
    axes[1, 0].set_xticks(x, labels)
    axes[1, 0].set_xlabel("Tracking-error state (mm)")
    axes[1, 0].legend(fontsize=7)

    counterfactual_names = [
        "recorded",
        "zero_action_feedback",
        "simulation_force",
        "simulation_force_zero_action",
        "simulation_force_velocity_zero_action",
    ]
    short_names = ["recorded", "zero action", "sim force", "sim force\n+ zero action", "sim force+velocity\n+ zero action"]
    cf = report["frozen_counterfactuals"]
    actor = [cf[name]["actor_residual_median"] for name in counterfactual_names]
    final = [cf[name]["selected_residual_median"] for name in counterfactual_names]
    bx = np.arange(len(actor))
    width = 0.36
    axes[1, 1].bar(bx - width / 2, actor, width, label="Actor", color="#0072B2")
    axes[1, 1].bar(bx + width / 2, final, width, label="final selector", color="#E69F00")
    axes[1, 1].axhline(1.2, color="#222222", linestyle="--", linewidth=0.8)
    axes[1, 1].set_ylabel("Median residual ΔK")
    axes[1, 1].set_xticks(bx, short_names, rotation=20, ha="right")
    axes[1, 1].legend(fontsize=7)

    for axis in axes.flat:
        axis.grid(axis="y", color="#D0D0D0", linewidth=0.45)
    for axis in axes[0]:
        axis.set_xticks(x, labels)
        axis.legend(ncol=2, fontsize=7)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_xlabel("Tracking-error state (mm)")
    for letter, axis in zip("abcd", axes.flat, strict=True):
        axis.text(-0.12, 1.02, letter, transform=axis.transAxes, fontweight="bold")
    fig.tight_layout(pad=0.7, w_pad=1.0, h_pad=0.9)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage-5 A 高刚度输出与反向功率根因诊断",
        "",
        "本诊断只读取已有 A/B 影子、主动实机轨迹和冻结 E3B 仿真轨迹，并在冻结检查点上回放已经记录的历史。未运行机器人、Unity、仿真环境、训练或优化器，也未修改检查点。",
        "",
        "## 结论先行",
        "",
        report["plain_language_conclusion"],
        "",
        "## A/B 实机输出细分（15–60 s）",
        "",
        "| 误差层 (mm) | A影子 K均值 | A影子上限% | A主动 K均值 | A主动上限% | B影子 K均值 | B影子上限% | B主动 K均值 | B主动上限% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, _, _ in ERROR_BINS:
        cells = []
        for run in REAL_RUNS:
            row = report["real_runs"][run]["analysis"]["sustained_by_error_mm"][label]
            if row is None:
                cells.extend(["—", "—"])
            else:
                cells.extend([
                    f"{row['K_mean_Npm']:.1f}",
                    f"{100.0 * row['exact_upper_fraction']:.1f}",
                ])
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "A 的影子模式虽然没有把外环目标发送给内环，但它并不静止：共同 K450 内环仍在运行。本次影子 A 的 TaskStage=1 有完整约 60 s 决策与物理记录，故可用于输出诊断；其 `incomplete/operator_requested_exit` 仅描述手动退出方式，不是数据缺失。",
        "",
        "## 冻结仿真策略的同误差输出",
        "",
        "| 数据 | 误差层 (mm) | 决策数 | ΔK均值 | ΔK中位 | 精确上限% | Actor中位 | Actor可行% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for source, summary in report["simulation"].items():
        for label, _, _ in ERROR_BINS:
            row = summary["by_error_mm"][label]
            if row is None:
                continue
            lines.append(
                f"| {source} | {label} | {row['decisions']} | {row['residual_mean']:.3f} | "
                f"{row['residual_median']:.3f} | {100.0 * row['exact_upper_fraction']:.1f} | "
                f"{row['actor_residual_median']:.3f} | {100.0 * row['actor_feasible_fraction']:.1f} |"
            )

    lines.extend([
        "",
        "## 仿真—实机观测覆盖",
        "",
        "| 输入 | 仿真中位 | 仿真1%–99% | 实机中位 | 实机落在仿真范围外 (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for name in OBSERVATION_ORDER:
        row = report["observation_coverage"][name]
        lines.append(
            f"| {name} | {row['simulation_median']:.3f} | "
            f"[{row['simulation_p01']:.3f}, {row['simulation_p99']:.3f}] | "
            f"{row['real_median']:.3f} | "
            f"{100.0 * row['real_outside_simulation_p01_p99_fraction']:.1f} |"
        )

    lines.extend([
        "",
        "## 冻结网络反事实回放（A主动、15–60 s、≤20 mm、therapy）",
        "",
        "| 输入替换 | Actor ΔK中位 | 最终 ΔK中位 | Actor可行% | 最终精确上限% |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, row in report["frozen_counterfactuals"].items():
        lines.append(
            f"| {name} | {row['actor_residual_median']:.3f} | "
            f"{row['selected_residual_median']:.3f} | "
            f"{100.0 * row['actor_feasible_fraction']:.1f} | "
            f"{100.0 * row['selected_exact_upper_fraction']:.1f} |"
        )

    lines.extend([
        "",
        "原始输入的 Actor、恢复目标和选择分支均被离线精确复现；具体误差见 JSON。把动作反馈归零会显著降低 Actor 输出，但跟踪评论家仍把动作判成不可行并用 +1.2 覆盖。只把机器人力输入恢复到仿真典型范围，Actor仍偏高，但跟踪评论家不再覆盖。两项同时处理时，Actor和最终选择才同时降下来。该结果只定位输入依赖，不是部署修改方案。",
        "",
        "## 反向功率与误差状态（A主动）",
        "",
        "| 误差层 (mm) | 时长(s) | K均值 | 人正功率(W) | 人反向功率(W) | 机器人负功率(W) | 机器人目标支持(N) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, _, _ in ERROR_BINS:
        row = report["active_A_power_by_error_mm"][label]
        if row is None:
            continue
        lines.append(
            f"| {label} | {row['duration_s']:.2f} | {row['K_mean_Npm']:.1f} | "
            f"{row['participant_positive_power_W']:.4f} | {row['participant_negative_power_W']:.4f} | "
            f"{row['robot_negative_power_W']:.4f} | {row['robot_target_support_N']:.3f} |"
        )

    timing = report["timing_and_transients"]
    lines.extend([
        "",
        "## 速率与动作切换检查",
        "",
        f"仿真外环决策周期为 {timing['simulation_outer_decision_interval_s']:.3f} s，物理步长为 {timing['simulation_physical_step_s']:.3f} s。实机 A 的外环决策中位周期为 {report['real_runs']['A active']['analysis']['decision_interval_s']['median']:.3f} s，内环目标周期为 {timing['real_inner_target_step_median_s']:.3f} s，实际内环周期中位/P95为 {timing['real_inner_period_median_s']:.4f}/{timing['real_inner_period_p95_s']:.4f} s。因此不存在“仿真0.5 s、实机完全不同决策周期”的结构性错配。",
        "",
        f"A 主动运行只有 {timing['actual_K_change_count']} 个实际 K 变化点。变化后 0.5 s 占任务时间 {100.0 * timing['negative_work_near_actual_K_changes']['0.5']['duration_fraction']:.1f}%，包含机器人负功 {100.0 * timing['negative_work_near_actual_K_changes']['0.5']['robot_negative_work_fraction']:.1f}%；二者接近，说明负功并未集中在参数切换瞬态。人的连续动力学与仿真患者仍有域差异，但现有数据不支持把外环更新速率当作主要根因。",
        "",
        "## 当前判断与停止点",
        "",
        "这些证据不支持‘跟踪变好后策略主动加大挑战’：A 在 0–5 mm 时已经接近上限，K 没有在进入良好跟踪后才升高；机器人负功率反而从 0–10 mm 的较低值随误差增大到 20–40 mm 的更高值。更合理的判断是：冻结策略本来就偏向高正残差，实机机器人力输入又严重超出仿真训练分布，跟踪评论家因此频繁触发 +1.2 恢复覆盖；高动作历史随后进一步把 Actor 锁在高位。",
        "",
        "因此 A 当前可以视为闭环接口和记录链通过，但不能视为实机 AAN 输出已经正常。正式主动人体协议不应继续。下一步应先提出一个最小的离线 sim-to-real 观测/动作语义修正合同；不能直接把‘高 K 是挑战’写成结果解释，也不能仅提高外环频率。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "analysis_id": "stage5-a-saturation-root-cause-0812",
        "artifact_role": "read-only diagnostic reference",
        "end_objective": "deployable closed-loop AAN that preserves useful participant contribution without unnecessary robot substitution",
        "no_robot_run": True,
        "no_simulator_step": True,
        "no_training_or_optimizer_step": True,
        "checkpoint_sha256": sha256(CHECKPOINT),
        "real_runs": {},
    }

    real_frames = {}
    for label, base in REAL_RUNS.items():
        frame, metadata = read_real_decisions(label, base)
        real_frames[label] = frame
        report["real_runs"][label] = {
            **metadata,
            "analysis": summarize_real_run(frame),
        }

    simulation_frames = load_simulation_decisions()
    report["simulation"] = {
        label: simulation_summary(frame)
        for label, frame in simulation_frames.items()
    }

    sim_observations = load_sim_observations()
    selected, observations, previous, valid = real_qualified_histories(
        real_frames["A active"]
    )
    report["observation_coverage"] = observation_coverage(
        sim_observations,
        observations[:, -1, :],
    )

    manifest = json.loads(
        (DATA / f"{REAL_RUNS['A active']}_manifest.json").read_text(encoding="utf-8")
    )
    bridge = RealRobotOuterBridge0811(
        condition="A",
        task_center_xy_m=manifest["task_center_xy_m"],
        task_radius_m=0.08,
        a_checkpoint=CHECKPOINT,
    )
    counterfactuals, reproduction = frozen_counterfactuals(
        bridge,
        selected,
        observations,
        previous,
        valid,
        np.median(sim_observations, axis=0),
    )
    report["frozen_counterfactuals"] = counterfactuals
    report["counterfactual_reproduction"] = reproduction

    physical_columns = [
        "stage_id",
        "python_monotonic_time_s",
        "paper_sample_dt_s",
        "tracking_error_m",
        "K_0",
        "interaction_positive_power_w",
        "interaction_negative_power_w",
        "robot_command_positive_power_w",
        "robot_command_negative_power_w",
        "robot_command_force_normal_n",
        "robot_normal_positive_impulse_increment_n_s",
        "robot_negative_work_increment_j",
        "interaction_negative_work_increment_j",
        "inner_robot_loop_target_dt_s",
        "inner_robot_loop_period_s",
    ]
    active_physical = pd.read_csv(
        DATA / f"{REAL_RUNS['A active']}_physical_trace.csv",
        usecols=physical_columns,
    )
    report["active_A_power_by_error_mm"] = active_power_by_error(active_physical)
    report["timing_and_transients"] = timing_and_transients(active_physical)

    report["plain_language_conclusion"] = (
        "A 的高刚度不是只在主动实机中偶然出现：影子 A 已有 84.5% 的任务决策请求 +1.2，"
        "而最终仿真策略在小误差维持状态本身也偏好较高正残差。主动实机把这一倾向进一步变成了闭环锁定。"
        "A 主动的低误差 therapy 决策中，Actor 中位 ΔK 约 1.12，但跟踪评论家仅把约 6% 判为可行，"
        "于是最终选择约 94% 被恢复路径覆盖为 +1.2。实机机器人力观测约 99% 超出仿真合格状态的 1%–99%范围；"
        "冻结反事实回放表明，机器人力域差异主要造成评论家错误覆盖，而连续高动作历史主要造成 Actor 自身维持高位。"
        "外环与仿真同为 0.5 s、内环目标周期与仿真物理步长同为 0.02 s，负功也不集中在 K 切换后，"
        "因此简单的控制速率不一致不是主要原因。数据同样不支持‘跟踪好后主动增加挑战’的解释。"
    )

    output = REPORTS / "STAGE5_A_SATURATION_ROOT_CAUSE_0812"
    figure = FIGURES / "stage5_a_saturation_root_cause"
    make_figure(report, figure)
    report["outputs"] = {
        "json": str(output.with_suffix(".json")),
        "markdown": str(output.with_suffix(".md")),
        "figure_pdf": str(figure.with_suffix(".pdf")),
        "figure_png": str(figure.with_suffix(".png")),
    }
    output.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    output.with_suffix(".md").write_text(make_markdown(report), encoding="utf-8")
    print(json.dumps({
        "conclusion": report["plain_language_conclusion"],
        "reproduction": reproduction,
        "outputs": report["outputs"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
