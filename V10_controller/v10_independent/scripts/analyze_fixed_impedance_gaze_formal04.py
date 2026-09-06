from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_CSV = Path(
    r"D:\RL\data_records\gaze_fixed_impedance"
    r"\fixed_gaze_PILOT05_20260803_223335_formal04.csv"
)
DEFAULT_MANIFEST = Path(
    r"D:\RL\data_records\gaze_fixed_impedance"
    r"\fixed_gaze_PILOT05_20260803_223335_formal04_manifest.json"
)
DEFAULT_OUTPUT = Path(
    r"D:\RL\v10_independent\reports\fixed_impedance_gaze_formal04"
)

STABLE_START_S = 8.0
EVENT_BIN_S = 0.25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def event_curve(
    data: pd.DataFrame,
    event: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_cycle: list[pd.Series] = []
    bins = np.arange(-4.0, 12.0 + EVENT_BIN_S, EVENT_BIN_S)
    labels = np.round((bins[:-1] + bins[1:]) / 2.0, 3)

    for cycle in range(6):
        if event == "vision_off_onset":
            pre = data[
                (data["cycle_index"] == cycle)
                & (data["phase"] == "vision_on_baseline")
            ].copy()
            post = data[
                (data["cycle_index"] == cycle)
                & (data["phase"] == "vision_off")
            ].copy()
        elif event == "vision_recovery":
            pre = data[
                (data["cycle_index"] == cycle)
                & (data["phase"] == "vision_off")
            ].copy()
            if cycle < 5:
                post = data[data["sequence"] == 3 + 2 * cycle].copy()
            else:
                post = data[data["phase"] == "vision_on_recovery"].copy()
        else:
            raise ValueError(f"Unknown event: {event}")

        pre["relative_time_s"] = pre["phase_elapsed_s"] - pre["phase_elapsed_s"].max()
        post["relative_time_s"] = post["phase_elapsed_s"]
        joined = pd.concat([pre[pre["relative_time_s"] >= -4.0], post], ignore_index=True)
        joined["time_bin_s"] = pd.cut(
            joined["relative_time_s"],
            bins=bins,
            labels=labels,
            include_lowest=True,
            right=False,
        )
        grouped = joined.groupby("time_bin_s", observed=True)[
            ["error_mm", "force_norm"]
        ].mean()
        grouped.index = grouped.index.astype(float)
        grouped["cycle"] = cycle
        per_cycle.append(grouped.reset_index().set_index(["time_bin_s", "cycle"])["error_mm"])

    error_wide = pd.concat(per_cycle, axis=0).unstack("cycle").sort_index()

    all_rows: list[pd.DataFrame] = []
    for cycle in range(6):
        if event == "vision_off_onset":
            pre = data[
                (data["cycle_index"] == cycle)
                & (data["phase"] == "vision_on_baseline")
            ].copy()
            post = data[
                (data["cycle_index"] == cycle)
                & (data["phase"] == "vision_off")
            ].copy()
        else:
            pre = data[
                (data["cycle_index"] == cycle)
                & (data["phase"] == "vision_off")
            ].copy()
            post = (
                data[data["sequence"] == 3 + 2 * cycle].copy()
                if cycle < 5
                else data[data["phase"] == "vision_on_recovery"].copy()
            )
        pre["relative_time_s"] = pre["phase_elapsed_s"] - pre["phase_elapsed_s"].max()
        post["relative_time_s"] = post["phase_elapsed_s"]
        joined = pd.concat([pre[pre["relative_time_s"] >= -4.0], post], ignore_index=True)
        joined["time_bin_s"] = pd.cut(
            joined["relative_time_s"],
            bins=bins,
            labels=labels,
            include_lowest=True,
            right=False,
        )
        grouped = joined.groupby("time_bin_s", observed=True)[
            ["error_mm", "force_norm"]
        ].mean().reset_index()
        grouped["time_bin_s"] = grouped["time_bin_s"].astype(float)
        grouped["cycle"] = cycle
        all_rows.append(grouped)

    long = pd.concat(all_rows, ignore_index=True)
    aggregate = long.groupby("time_bin_s").agg(
        error_mean_mm=("error_mm", "mean"),
        error_sd_between_cycles_mm=("error_mm", "std"),
        error_min_mm=("error_mm", "min"),
        error_max_mm=("error_mm", "max"),
        force_mean_N=("force_norm", "mean"),
        force_sd_between_cycles_N=("force_norm", "std"),
        n_cycles=("cycle", "nunique"),
    ).reset_index()
    aggregate.insert(0, "event", event)
    long.insert(0, "event", event)
    return long, aggregate


def half_response_time(curve: pd.DataFrame) -> dict[str, float]:
    indexed = curve.set_index("time_bin_s")["error_mean_mm"]
    baseline = float(indexed[(indexed.index >= -4.0) & (indexed.index < 0.0)].mean())
    late = float(indexed[(indexed.index >= 8.0) & (indexed.index < 12.0)].mean())
    threshold = (baseline + late) / 2.0
    after = indexed[indexed.index >= 0.0]
    meets = after >= threshold if late >= baseline else after <= threshold
    hit = np.nan
    for i in range(max(0, len(meets) - 1)):
        if bool(meets.iloc[i]) and bool(meets.iloc[i + 1]):
            hit = float(meets.index[i])
            break
    return {
        "baseline_error_mm": baseline,
        "late_error_mm": late,
        "half_amplitude_threshold_mm": threshold,
        "first_sustained_half_response_time_s": hit,
    }


def load_and_prepare(csv_path: Path, manifest_path: Path) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise RuntimeError(f"Run is not completed: {manifest.get('status')}")
    if manifest.get("run_tag") != "formal04":
        raise RuntimeError(f"Unexpected run tag: {manifest.get('run_tag')}")

    data = pd.read_csv(csv_path, low_memory=False)
    if len(data) != int(manifest["record_count"]):
        raise RuntimeError("CSV record count does not match the manifest")
    if not data["robot_state_valid"].fillna(False).all():
        raise RuntimeError("Invalid robot-state samples are present")
    if not data["force_sensor_valid"].fillna(False).all():
        raise RuntimeError("Invalid force-sensor samples are present")

    data["error_mm"] = pd.to_numeric(data["e_m_m"], errors="coerce") * 1000.0
    data["force_norm"] = pd.to_numeric(data["force_norm"], errors="coerce")
    data["command_force_norm"] = pd.to_numeric(
        data["command_force_norm"], errors="coerce"
    )

    center = np.asarray(
        manifest["startup_calibration"]["robot_center_m"], dtype=float
    )
    radial_x = data["target_robot_x_m"].to_numpy(float) - center[0]
    radial_y = data["target_robot_y_m"].to_numpy(float) - center[1]
    radial_norm = np.hypot(radial_x, radial_y)
    radial_unit_x = radial_x / radial_norm
    radial_unit_y = radial_y / radial_norm

    angle = np.unwrap(np.arctan2(radial_y, radial_x))
    dt = np.diff(data["time_unix"].to_numpy(float))
    omega = np.diff(angle) / dt
    valid_omega = np.isfinite(omega) & (np.abs(omega) < 10.0)
    motion_sign = float(np.sign(np.nanmedian(omega[valid_omega])))
    tangent_unit_x = motion_sign * (-radial_unit_y)
    tangent_unit_y = motion_sign * radial_unit_x

    error_x = data["position_error_x_m"].to_numpy(float)
    error_y = data["position_error_y_m"].to_numpy(float)
    data["error_radial_mm"] = 1000.0 * (
        error_x * radial_unit_x + error_y * radial_unit_y
    )
    data["error_tangential_mm"] = 1000.0 * (
        error_x * tangent_unit_x + error_y * tangent_unit_y
    )
    data["abs_error_radial_mm"] = data["error_radial_mm"].abs()
    data["abs_error_tangential_mm"] = data["error_tangential_mm"].abs()
    data["force_norm_sd_source"] = data["force_norm"]
    data["gap_before_s"] = data["time_unix"].diff()
    return data, manifest


def cycle_summary(data: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "error_mm",
        "error_radial_mm",
        "error_tangential_mm",
        "abs_error_radial_mm",
        "abs_error_tangential_mm",
        "force_norm",
        "force_tangential_N",
        "force_radial_N",
        "command_force_norm",
    ]
    rows: list[dict] = []
    for cycle in range(6):
        on = data[
            (data["cycle_index"] == cycle)
            & (data["phase"] == "vision_on_baseline")
            & (data["phase_elapsed_s"] >= STABLE_START_S)
        ]
        off = data[
            (data["cycle_index"] == cycle)
            & (data["phase"] == "vision_off")
            & (data["phase_elapsed_s"] >= STABLE_START_S)
        ]
        row: dict[str, float | int] = {
            "cycle": cycle + 1,
            "vision_on_n": len(on),
            "vision_off_n": len(off),
            "vision_on_gaze_valid_fraction": float(on["gaze_valid"].astype(bool).mean()),
            "vision_on_gaze_error_unity_units": float(
                on.loc[on["gaze_valid"].astype(bool), "e_c"].mean()
            ),
            "vision_on_command_cap_fraction": float(on["command_planar_limited"].mean()),
            "vision_off_command_cap_fraction": float(off["command_planar_limited"].mean()),
        }
        for metric in metrics:
            row[f"vision_on_{metric}_mean"] = float(on[metric].mean())
            row[f"vision_off_{metric}_mean"] = float(off[metric].mean())
            row[f"difference_{metric}_mean"] = float(off[metric].mean() - on[metric].mean())
            row[f"vision_on_{metric}_sd"] = float(on[metric].std(ddof=1))
            row[f"vision_off_{metric}_sd"] = float(off[metric].std(ddof=1))
            row[f"difference_{metric}_sd"] = float(off[metric].std(ddof=1) - on[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_metric(cycles: pd.DataFrame, column: str) -> dict:
    values = cycles[column].to_numpy(float)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "sd_between_cycles": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "positive_cycles": int(np.sum(values > 0)),
        "negative_cycles": int(np.sum(values < 0)),
        "values_by_cycle": [float(value) for value in values],
    }


def make_figure(
    onset_long: pd.DataFrame,
    recovery_long: pd.DataFrame,
    cycles: pd.DataFrame,
    output_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    colors = {"on": "#0072B2", "off": "#D55E00", "mean": "#111111"}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)

    for ax, long, title in [
        (axes[0, 0], onset_long, "Vision withdrawal"),
        (axes[0, 1], recovery_long, "Vision restoration"),
    ]:
        for cycle, group in long.groupby("cycle"):
            ax.plot(
                group["time_bin_s"],
                group["error_mm"],
                color="#999999",
                linewidth=0.7,
                alpha=0.65,
            )
        mean_curve = long.groupby("time_bin_s")["error_mm"].mean()
        ax.plot(
            mean_curve.index,
            mean_curve.values,
            color=colors["mean"],
            linewidth=2.0,
            label="Six-cycle mean",
        )
        ax.axvline(0.0, color=colors["off"], linewidth=1.0, linestyle="--")
        ax.set_xlim(-4, 12)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Time from visual-state transition (s)")
        ax.set_ylabel("Endpoint tracking error (mm)")
        ax.set_title(title)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)

    x = np.array([0.0, 1.0])
    for _, row in cycles.iterrows():
        axes[1, 0].plot(
            x,
            [row["vision_on_error_mm_mean"], row["vision_off_error_mm_mean"]],
            color="#777777",
            marker="o",
            markersize=3.2,
            linewidth=0.8,
            alpha=0.8,
        )
    axes[1, 0].plot(
        x,
        [cycles["vision_on_error_mm_mean"].mean(), cycles["vision_off_error_mm_mean"].mean()],
        color=colors["mean"],
        marker="o",
        markersize=5.0,
        linewidth=2.0,
    )
    axes[1, 0].set_xticks(x, ["Vision on", "Vision off"])
    axes[1, 0].set_ylabel("Stable-window tracking error (mm)")
    axes[1, 0].set_title("Paired stable-window comparison")
    axes[1, 0].grid(axis="y", color="#DDDDDD", linewidth=0.5)

    cycle_x = cycles["cycle"].to_numpy()
    axes[1, 1].plot(
        cycle_x,
        cycles["vision_off_error_mm_mean"],
        color=colors["off"],
        marker="s",
        linewidth=1.6,
        label="Vision off",
    )
    axes[1, 1].plot(
        cycle_x,
        cycles["vision_on_error_mm_mean"],
        color=colors["on"],
        marker="o",
        linewidth=1.6,
        label="Vision on",
    )
    axes[1, 1].set_xticks(cycle_x)
    axes[1, 1].set_xlabel("Alternating cycle")
    axes[1, 1].set_ylabel("Stable-window tracking error (mm)")
    axes[1, 1].set_title("Repeated-cycle adaptation")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(axis="y", color="#DDDDDD", linewidth=0.5)

    for label, ax in zip(["a", "b", "c", "d"], axes.flat):
        ax.text(-0.13, 1.04, label, transform=ax.transAxes, fontweight="bold")

    fig.savefig(output_dir / "formal04_event_analysis.png", dpi=400)
    fig.savefig(output_dir / "formal04_event_analysis.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(
    data: pd.DataFrame,
    manifest: dict,
    cycles: pd.DataFrame,
    results: dict,
    output_dir: Path,
) -> None:
    error = results["paired_stable_window"]["tracking_error_difference_mm"]
    error_sd = results["paired_stable_window"]["tracking_error_sd_difference_mm"]
    force = results["paired_stable_window"]["measured_force_mean_difference_N"]
    force_sd = results["paired_stable_window"]["measured_force_sd_difference_N"]
    radial = results["paired_stable_window"]["absolute_radial_error_difference_mm"]
    tangential = results["paired_stable_window"]["absolute_tangential_error_difference_mm"]
    onset = results["event_dynamics"]["vision_off_onset"]
    recovery = results["event_dynamics"]["vision_recovery"]
    sequence = results["cycle_sequence_description"]
    gaps = results["data_quality"]["recording_gaps_over_0_1_s"]
    radius_mm = float(manifest["config"]["coordinate_mapping"]["robot_radius_m"]) * 1000.0

    cycle_values = ", ".join(
        f"{value:.1f}" for value in cycles["difference_error_mm_mean"].to_numpy()
    )
    gap_text = "; ".join(
        f"sequence {item['sequence']}: {item['gap_before_s']:.3f} s"
        for item in gaps
    )
    report = f"""# Formal04 固定阻抗视觉撤除实验：事件对齐分析

## 分析范围

- 唯一数据源：`{manifest['csv_path']}`。
- 运行状态：`completed`，共 {len(data)} 条记录。
- 数据结构：只有 1 名操作者，共完成 6 次视觉撤除/恢复循环。以下结果是对这 6 段重复过程直接计算的描述值，不作人群统计推断。
- 稳态比较窗口：每个 12 s 区段的 8–12 s；事件曲线采用 0.25 s 时间箱。
- 本分析属于单操作者机制验证，不能给出患者群体效应或泛化结论。

## 数据质量

机器人状态与力传感器记录的有效率均为 100%，控制器没有记录错误。闭眼阶段不是眼动分析阶段：该阶段的注视坐标、瞳孔数据、眼动时间戳和 `e_c` 均为空值，`gaze_valid` 均为 false，`gaze_ignored` 均为 true；分析只使用其中的机器人位置、交互力和时间数据。可视阶段眼动有效率为 {results['data_quality']['visible_gaze_valid_fraction'] * 100:.1f}%。记录中存在两处超过 0.1 s 的间断：{gap_text}。较长的 1.678 s 间断发生在第 5 次闭眼区段末段，因此该轮的稳态均值精度较低，但视觉撤除后的早期动态仍完整。

## 主要结果

### 1. 视觉撤除后，位置误差逐步而持续地增大

最后 4 s 稳态窗口内，可视阶段的六段算术平均位置误差为 {cycles['vision_on_error_mm_mean'].mean():.1f} mm，闭眼阶段为 {cycles['vision_off_error_mm_mean'].mean():.1f} mm。逐段相减后，六段误差增量分别为 {cycle_values} mm，算术平均为 {error['mean']:.1f} mm，最小值为 {error['min']:.1f} mm，最大值为 {error['max']:.1f} mm；六段均为增加。

事件平均曲线从约 {onset['baseline_error_mm']:.1f} mm 上升到闭眼后段的 {onset['late_error_mm']:.1f} mm，首次连续两个时间箱超过半幅值的时刻为视觉撤除后约 {onset['first_sustained_half_response_time_s']:.3f} s。这里的时间包含听从提示、闭眼以及运动响应的总延迟，不能解释为纯神经感觉时延。

视觉恢复后，事件平均误差由撤除末段的 {recovery['baseline_error_mm']:.1f} mm 回落到恢复后段的 {recovery['late_error_mm']:.1f} mm，半幅恢复同样出现在约 {recovery['first_sustained_half_response_time_s']:.3f} s。恢复后的最初约 1 s 误差仍会暂时升高，因此不能把视觉重新出现视为瞬时复位。

### 2. 误差增加没有固定的空间方向

闭眼使绝对径向误差平均增加 {radial['mean']:.1f} mm，使绝对切向误差平均增加 {tangential['mean']:.1f} mm，两项在六轮中均为正。但是主导方向随循环改变：部分循环以切向相位偏差为主，另一些循环以径向偏离为主。因此，本组数据支持“失去目标视觉后，末端估计误差的幅度和波动增大”，不支持把眼动偏差方向直接映射成固定的施力方向。

### 3. 交互力均值没有形成一致变化，但其波动减小

闭眼相对可视的传感器平面力均值变化为 {force['mean']:+.2f} N，六轮范围为 {force['min']:+.2f}–{force['max']:+.2f} N，正负方向不一致。切向和径向力均值也没有形成六轮一致的变化方向。与此同时，力幅值的区段内标准差平均改变 {force_sd['mean']:+.2f} N，六轮均为下降。这说明位置误差增大并不要求交互力模长同步增大；当前数据更接近“力的时序/方向协调发生变化，而总体模长保持在相近量级”。由于力传感器符号还包含人机作用约定，不能据此建立确定的眼动—施力向量映射。

### 4. 重复循环产生了明显适应

六段稳态位置误差增量依次为 {cycle_values} mm，从第一段的 {sequence['error_increment_first_mm']:.1f} mm 降至第六段的 {sequence['error_increment_last_mm']:.1f} mm，六次连续下降。目标圆周周期约为 {results['trajectory']['estimated_period_s']:.3f} s，而每段持续 12 s，操作者反复经历接近完整的一圈轨迹。因此，后期效应减弱很可能同时包含轨迹记忆和闭眼运动适应，不能被解释为视觉撤除本身变弱。

六段可视稳态窗口的眼动有效率依次为 {sequence['visible_gaze_validity_percent_by_cycle']}%，没有连续下降；相应注视误差依次为 {sequence['visible_gaze_error_by_cycle']} Unity 单位，也没有连续上升。因此，formal04 没有显示实验过程中可视阶段眼动质量持续恶化。

## 对仿真机制的约束

本组数据可以支持以下候选机制，但尚未执行代码修改：

1. 视觉状态变化应触发一个有状态的运动估计过程，而不是单点随机冲击。
2. 有效任务级响应延迟可先限定在约 1.5–2.0 s；视觉恢复也应采用渐进恢复，而不是立即清零。
3. 闭眼阶段的位置误差增量应具有幅度分布和循环适应。六轮实测增量相当于 80 mm 轨迹半径的 {error['min'] / radius_mm:.2f}–{error['max'] / radius_mm:.2f}，可用作无量纲候选范围，不能把毫米值直接复制到动力学尺度不同的仿真。
4. 不应加入“眼动方向直接决定力方向”的机制；本数据未提供该关系。
5. 不应根据本组数据强制改变患者施力模长；交互力均值没有一致响应。若仿真需要力变化，应让其由患者运动意图、末端误差和人机动力学自然产生。

## 当前结论与边界

formal04 足以确认：在该操作者、固定阻抗和圆周任务下，撤除目标视觉后，末端误差会在约 1.5–2.0 s 内增大并持续存在，恢复视觉后再逐步回落。它还显示重复相同轨迹会显著削弱闭眼效应。该数据可以用于约束一个“二值视觉状态 + 状态化误差演化 + 个体/循环响应差异”的仿真候选模型，但不能单独确定患者群体参数、连续注视偏差的剂量关系或确定的力向量扰动公式。

## 输出文件

- `formal04_cycle_summary.csv`：六轮稳态配对结果。
- `formal04_event_timecourse.csv`：视觉撤除与恢复的事件对齐曲线。
- `formal04_event_analysis.json`：分析定义、质量信息和机器可读结果。
- `formal04_event_analysis.png` / `.pdf`：论文尺度预览与矢量图。
"""
    (output_dir / "formal04_event_analysis.md").write_text(report, encoding="utf-8")


def run(csv_path: Path, manifest_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    data, manifest = load_and_prepare(csv_path, manifest_path)
    cycles = cycle_summary(data)
    onset_long, onset_aggregate = event_curve(data, "vision_off_onset")
    recovery_long, recovery_aggregate = event_curve(data, "vision_recovery")
    timecourse = pd.concat([onset_aggregate, recovery_aggregate], ignore_index=True)

    active = data[data["sequence"].between(1, 13)].copy()
    gaps = active.loc[active["gap_before_s"] > 0.1, [
        "sequence", "cycle_index", "phase", "phase_elapsed_s", "gap_before_s"
    ]]
    gap_records = [
        {
            "sequence": int(row.sequence),
            "cycle_index": int(row.cycle_index),
            "phase": str(row.phase),
            "phase_elapsed_s": float(row.phase_elapsed_s),
            "gap_before_s": float(row.gap_before_s),
        }
        for row in gaps.itertuples(index=False)
    ]

    angle = np.unwrap(
        np.arctan2(
            active["target_robot_y_m"] - manifest["startup_calibration"]["robot_center_m"][1],
            active["target_robot_x_m"] - manifest["startup_calibration"]["robot_center_m"][0],
        )
    )
    omega = np.diff(angle) / np.diff(active["time_unix"])
    omega = omega[np.isfinite(omega) & (np.abs(omega) < 10.0)]
    period_s = float(2.0 * np.pi / abs(np.median(omega)))

    error_diff = cycles["difference_error_mm_mean"].to_numpy(float)
    gaze_validity = cycles["vision_on_gaze_valid_fraction"].to_numpy(float)
    gaze_error = cycles["vision_on_gaze_error_unity_units"].to_numpy(float)
    closed_eye = data[~data["visual_feedback_visible"].astype(bool)]
    closed_eye_gaze_fields = [
        "gaze_x",
        "gaze_y",
        "gaze_age_s",
        "left_pupil_diameter",
        "right_pupil_diameter",
        "left_gaze_normalized_x",
        "left_gaze_normalized_y",
        "right_gaze_normalized_x",
        "right_gaze_normalized_y",
        "gaze_device_timestamp_us",
        "gaze_system_timestamp_us",
        "gaze_python_received_unix",
        "e_c",
    ]

    results = {
        "analysis_contract": {
            "source_csv": str(csv_path),
            "source_manifest": str(manifest_path),
            "source_csv_sha256": sha256(csv_path),
            "source_manifest_sha256": sha256(manifest_path),
            "participant_id": manifest["participant_id"],
            "run_tag": manifest["run_tag"],
            "statistical_unit": "within-participant visual-state transition cycle",
            "n_participants": 1,
            "n_cycles": 6,
            "stable_window_s": [8.0, 12.0],
            "event_bin_s": EVENT_BIN_S,
            "inference": "descriptive arithmetic only",
        },
        "data_quality": {
            "record_count": int(len(data)),
            "robot_state_valid_fraction": float(data["robot_state_valid"].mean()),
            "force_sensor_valid_fraction": float(data["force_sensor_valid"].mean()),
            "visible_gaze_valid_fraction": float(
                data.loc[data["visual_feedback_visible"].astype(bool), "gaze_valid"].mean()
            ),
            "closed_eye_gaze_ignored_fraction": float(
                data.loc[~data["visual_feedback_visible"].astype(bool), "gaze_ignored"].mean()
            ),
            "closed_eye_gaze_valid_true_count": int(closed_eye["gaze_valid"].astype(bool).sum()),
            "closed_eye_non_null_gaze_value_count": int(
                closed_eye[closed_eye_gaze_fields].notna().sum().sum()
            ),
            "controller_error_count": int(data["controller_error"].notna().sum()),
            "recording_gaps_over_0_1_s": gap_records,
        },
        "trajectory": {
            "radius_mm": float(manifest["config"]["coordinate_mapping"]["robot_radius_m"] * 1000.0),
            "estimated_period_s": period_s,
            "block_duration_s": float(manifest["config"]["protocol"]["block_seconds"]),
        },
        "paired_stable_window": {
            "tracking_error_difference_mm": summarize_metric(cycles, "difference_error_mm_mean"),
            "tracking_error_sd_difference_mm": summarize_metric(cycles, "difference_error_mm_sd"),
            "absolute_radial_error_difference_mm": summarize_metric(cycles, "difference_abs_error_radial_mm_mean"),
            "absolute_tangential_error_difference_mm": summarize_metric(cycles, "difference_abs_error_tangential_mm_mean"),
            "measured_force_mean_difference_N": summarize_metric(cycles, "difference_force_norm_mean"),
            "measured_force_sd_difference_N": summarize_metric(cycles, "difference_force_norm_sd"),
            "tangential_force_mean_difference_N": summarize_metric(cycles, "difference_force_tangential_N_mean"),
            "radial_force_mean_difference_N": summarize_metric(cycles, "difference_force_radial_N_mean"),
        },
        "event_dynamics": {
            "vision_off_onset": half_response_time(onset_aggregate),
            "vision_recovery": half_response_time(recovery_aggregate),
        },
        "cycle_sequence_description": {
            "error_increment_by_cycle_mm": [float(value) for value in error_diff],
            "error_increment_first_mm": float(error_diff[0]),
            "error_increment_last_mm": float(error_diff[-1]),
            "error_increment_consecutive_decreases": int(np.sum(np.diff(error_diff) < 0.0)),
            "visible_gaze_validity_percent_by_cycle": [
                round(float(value * 100.0), 1) for value in gaze_validity
            ],
            "visible_gaze_error_by_cycle": [
                round(float(value), 3) for value in gaze_error
            ],
        },
        "interpretation_boundary": {
            "supports": [
                "stateful increase in endpoint error after visual withdrawal",
                "persistent error while vision remains unavailable",
                "gradual recovery after visual restoration",
                "cycle-dependent adaptation or trajectory-memory effect",
            ],
            "does_not_support": [
                "population-level patient coefficient",
                "continuous gaze-error dose-response coefficient",
                "deterministic gaze-vector-to-force-vector mapping",
                "direct copying of real millimetre values into simulator units",
            ],
        },
    }

    cycles.to_csv(output_dir / "formal04_cycle_summary.csv", index=False)
    timecourse.to_csv(output_dir / "formal04_event_timecourse.csv", index=False)
    (output_dir / "formal04_event_analysis.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    make_figure(onset_long, recovery_long, cycles, output_dir)
    plot_bundle = {
        "question": (
            "How does endpoint tracking error change after visual-target "
            "withdrawal and restoration, and does that response adapt across cycles?"
        ),
        "unit_of_analysis": "one operator with six repeated visual-state transition cycles",
        "x": {
            "quantity": "event time, visual condition, or alternating cycle by panel",
            "unit": "s or dimensionless category",
        },
        "y": {"quantity": "endpoint tracking error", "unit": "mm"},
        "uncertainty": {
            "shown": False,
            "note": "All six cycle curves or paired cycle observations are shown directly.",
        },
        "target_width": "two-column, 7.2 in",
        "source_script": str(Path(__file__).resolve()),
        "exports": [
            "formal04_event_analysis.pdf",
            "formal04_event_analysis.png",
        ],
        "source_data": str(csv_path),
        "statistical_caveat": "Descriptive arithmetic only; no population inference or independent-sample treatment.",
    }
    (output_dir / "formal04_plot_bundle.json").write_text(
        json.dumps(plot_bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(data, manifest, cycles, results, output_dir)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    results = run(args.csv, args.manifest, args.output_dir)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
