"""Reanalyse the retained 0814 active A/B runs from gaze to patient response."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "data_records"
REPORT_ROOT = ROOT / "reports"
RUNS = {
    "A": "experiment_data_20260814_191850_336773",
    "B": "experiment_data_20260814_192216_634646",
}
WINDOWS = (
    (-0.5, 0.0, "pre_0p5s"),
    (0.0, 0.5, "post_0_0p5s"),
    (0.5, 1.0, "post_0p5_1s"),
    (1.0, 2.0, "post_1_2s"),
    (2.0, 3.0, "post_2_3s"),
)


def _load(condition: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = DATA_ROOT / RUNS[condition]
    physical = pd.read_csv(base.with_name(base.name + "_physical_trace.csv"))
    decisions = pd.read_csv(base.with_name(base.name + "_decision_trace.csv"))
    decisions = (
        decisions.sort_values("outer_decision_index")
        .drop_duplicates("outer_decision_index", keep="last")
        .reset_index(drop=True)
    )
    origin = float(decisions["python_monotonic_time_s"].iloc[0])
    physical["trial_time_s"] = physical["python_monotonic_time_s"] - origin
    decisions["trial_time_s"] = decisions["python_monotonic_time_s"] - origin
    return physical, decisions


def _gaze_quality(frame: pd.DataFrame) -> dict[str, object]:
    left = frame["left_gaze_point_validity"].fillna(False).astype(bool)
    right = frame["right_gaze_point_validity"].fillna(False).astype(bool)
    fused = frame[["Gaze_x", "Gaze_y"]].fillna(0.0)
    nonzero = ~np.isclose(fused.to_numpy(float), 0.0).all(axis=1)
    nonzero_unique = fused.loc[nonzero].drop_duplicates()
    return {
        "rows": int(len(frame)),
        "left_valid_rows": int(left.sum()),
        "right_valid_rows": int(right.sum()),
        "any_eye_valid_rows": int((left | right).sum()),
        "both_eyes_valid_rows": int((left & right).sum()),
        "any_eye_valid_fraction": float((left | right).mean()),
        "both_eyes_valid_fraction": float((left & right).mean()),
        "fused_gaze_nonzero_rows": int(nonzero.sum()),
        "fused_gaze_unique_coordinate_count": int(fused.drop_duplicates().shape[0]),
        "fused_nonzero_unique_coordinate_count": int(nonzero_unique.shape[0]),
        "gaze_relative_error_quantiles": {
            str(q): float(v)
            for q, v in frame["gaze_target_relative_error"]
            .quantile([0.0, 0.5, 0.9, 1.0])
            .items()
        },
    }


def _independent_challenge_anchors(decisions: pd.DataFrame) -> tuple[list[int], list[int]]:
    selected = decisions["outer_delayed_fallback_reason"].eq(
        "selected_processed_gaze_reduction"
    )
    starts = list(decisions.index[selected & ~selected.shift(fill_value=False)])
    anchors: list[int] = []
    for index in starts:
        onset = float(decisions.loc[index, "trial_time_s"])
        if not anchors:
            anchors.append(int(index))
            continue
        previous = float(decisions.loc[anchors[-1], "trial_time_s"])
        if onset >= previous + 3.0:
            anchors.append(int(index))
    return [int(index) for index in starts], anchors


def _summarize_window(frame: pd.DataFrame) -> dict[str, float]:
    duration = float(frame["paper_sample_dt_s"].sum())
    participant_impulse = float(
        frame["interaction_motion_positive_impulse_increment_n_s"].sum()
    )
    robot_motion_impulse = float(
        frame["robot_motion_positive_impulse_increment_n_s"].sum()
    )
    total_motion_support = participant_impulse + robot_motion_impulse
    weights = frame["paper_sample_dt_s"].to_numpy(float)
    return {
        "duration_s": duration,
        "participant_useful_force_n": participant_impulse / duration,
        "participant_positive_power_w": float(
            frame["interaction_positive_work_increment_j"].sum() / duration
        ),
        "robot_target_support_n": float(
            frame["robot_normal_positive_impulse_increment_n_s"].sum() / duration
        ),
        "robot_positive_power_w": float(
            frame["robot_positive_work_increment_j"].sum() / duration
        ),
        "participant_positive_motion_share": (
            participant_impulse / total_motion_support
            if total_motion_support > 1e-12
            else float("nan")
        ),
        "tracking_error_mean_mm": float(
            1000.0 * np.average(frame["tracking_error_m"], weights=weights)
        ),
        "within_20mm_fraction": float(
            np.average(frame["tracking_within_20mm"], weights=weights)
        ),
        "K_mean_n_per_m": float(np.average(frame["K_0"], weights=weights)),
    }


def _event_windows(
    physical: pd.DataFrame,
    decisions: pd.DataFrame,
    anchors: list[int],
) -> dict[str, object]:
    per_event: list[dict[str, object]] = []
    pooled: dict[str, list[pd.DataFrame]] = {name: [] for _, _, name in WINDOWS}
    for number, index in enumerate(anchors, start=1):
        onset = float(decisions.loc[index, "trial_time_s"])
        event = {
            "event": number,
            "decision_index": int(decisions.loc[index, "outer_decision_index"]),
            "onset_s": onset,
            "requested_delta_k": float(decisions.loc[index, "outer_requested_delta_k"]),
            "policy_selected_delta_k": float(
                decisions.loc[index, "outer_policy_selected_residual_target"]
            ),
            "same_history_B_delta_k": float(
                decisions.loc[index, "outer_base_B_residual_target"]
            ),
            "windows": {},
        }
        for low, high, name in WINDOWS:
            block = physical.loc[
                (physical["trial_time_s"] >= onset + low)
                & (physical["trial_time_s"] < onset + high)
            ].copy()
            if block.empty:
                raise ValueError(f"empty {name} window at {onset:.3f} s")
            pooled[name].append(block)
            event["windows"][name] = _summarize_window(block)
        per_event.append(event)
    return {
        "nonoverlapping_anchor_rule": "greedy onset spacing of at least 3.0 s",
        "event_count": len(per_event),
        "events": per_event,
        "pooled_windows": {
            name: _summarize_window(pd.concat(blocks, ignore_index=True))
            for name, blocks in pooled.items()
        },
    }


def analyze() -> dict[str, object]:
    physical_a, decisions_a = _load("A")
    physical_b, decisions_b = _load("B")
    selected = decisions_a["outer_delayed_fallback_reason"].eq(
        "selected_processed_gaze_reduction"
    )
    selected_rows = decisions_a.loc[selected].copy()
    starts, anchors = _independent_challenge_anchors(decisions_a)

    left = selected_rows["left_gaze_point_validity"].fillna(False).astype(bool)
    right = selected_rows["right_gaze_point_validity"].fillna(False).astype(bool)
    policy_difference = (
        selected_rows["outer_policy_selected_residual_target"]
        - selected_rows["outer_base_B_residual_target"]
    )
    executed_difference = (
        selected_rows["outer_requested_delta_k"]
        - selected_rows["outer_base_B_residual_target"]
    )
    return {
        "analysis_id": "engineering-ab-gaze-patient-response-0815",
        "source_runs": RUNS,
        "measurement_presence": {
            "gaze": True,
            "patient_task_direction_impulse_and_work": True,
            "robot_support_impulse_and_work": True,
            "tracking_kinematics_impedance_and_decisions": True,
            "formal_G_S_M_event_labels": False,
        },
        "gaze_signal_quality": {
            "A": _gaze_quality(physical_a),
            "B": _gaze_quality(physical_b),
        },
        "A_gaze_path": {
            "decision_count": int(len(decisions_a)),
            "processed_gaze_present_rows": int(
                decisions_a["outer_processed_gaze_present"]
                .fillna(False)
                .astype(bool)
                .sum()
            ),
            "selected_reduction_rows": int(selected.sum()),
            "selected_contiguous_bouts": len(starts),
            "selected_rows_any_eye_valid": int((left | right).sum()),
            "selected_rows_both_eyes_valid": int((left & right).sum()),
            "policy_target_minus_same_history_B": {
                "negative_count": int((policy_difference < -1e-9).sum()),
                "mean": float(policy_difference.mean()),
                "median": float(policy_difference.median()),
            },
            "executed_request_minus_same_history_B": {
                "negative_count": int((executed_difference < -1e-9).sum()),
                "positive_count": int((executed_difference > 1e-9).sum()),
                "mean": float(executed_difference.mean()),
                "median": float(executed_difference.median()),
            },
        },
        "A_nonoverlapping_challenge_windows": _event_windows(
            physical_a, decisions_a, anchors
        ),
    }


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def markdown(report: dict[str, object]) -> str:
    gaze = report["gaze_signal_quality"]
    path = report["A_gaze_path"]
    windows = report["A_nonoverlapping_challenge_windows"]["pooled_windows"]
    lines = [
        "# 0814 实机 A/B 眼动与患者响应复分析",
        "",
        "## 直接结论",
        "",
        "原始记录并不缺少眼动、患者贡献、机器人支持、功率或做功字段。真正的问题是这两次工程运行中的眼动有效性：A 的眼动处理路径几乎全程被激活，但绝大多数激活时刻没有有效眼动样本。因此，这批数据能够证明 A 的眼动分支会改变辅助并触发后续闭环恢复，却不能把这种改变归因于真实注视偏离，也不能证明患者参与提高。",
        "",
        "## 眼动数据有效性",
        "",
        "| 条件 | 物理采样 | 至少单眼有效 | 双眼有效 | 融合坐标种类 | 非零融合坐标种类 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in ("A", "B"):
        item = gaze[condition]
        lines.append(
            f"| {condition} | {item['rows']} | {item['any_eye_valid_rows']} ({_pct(item['any_eye_valid_fraction'])}) | "
            f"{item['both_eyes_valid_rows']} ({_pct(item['both_eyes_valid_fraction'])}) | "
            f"{item['fused_gaze_unique_coordinate_count']} | {item['fused_nonzero_unique_coordinate_count']} |"
        )
    lines.extend([
        "",
        f"A 共 {path['decision_count']} 次外环决策，其中 {path['processed_gaze_present_rows']} 次被处理器判为存在异常眼动。66 次眼动分支减辅决策中，只有 {path['selected_rows_any_eye_valid']} 次至少单眼有效，双眼同时有效为 {path['selected_rows_both_eyes_valid']} 次。B 的融合眼动坐标全程为 `(0, 0)`；A 也只有一个非零融合坐标，之后被保持使用。无效或保持坐标相对圆周目标产生约一个任务半径的误差，因而被 0.35 阈值持续判成异常眼动。",
        "",
        "## A 分支实际完成了什么",
        "",
        f"在全部 66 次眼动分支选择中，A 的策略目标相对同一机械历史下的 B 目标全部更低，平均差 {path['policy_target_minus_same_history_B']['mean']:.3f}，中位差 {path['policy_target_minus_same_history_B']['median']:.3f}。经过保持和变化率约束后，实际请求仍有 {path['executed_request_minus_same_history_B']['negative_count']}/66 次低于 B，平均差 {path['executed_request_minus_same_history_B']['mean']:.3f}。因此，A 的附加路径确实执行了选择性减辅；但本次触发信号不能认定为有效注视事件。",
        "",
        "## 患者优先的两时间尺度结果",
        "",
        f"把 15 段连续减辅合并为 {report['A_nonoverlapping_challenge_windows']['event_count']} 个互不重叠的 3 秒响应窗口后，得到：",
        "",
        "| 窗口 | 患者有效任务方向力 (N) | 患者正向功率 (W) | 机器人目标方向支持 (N) | 患者支撑占比 | 20 mm 内比例 | 平均 K (N/m) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    labels = (
        ("pre_0p5s", "前 0.5 s"),
        ("post_0_0p5s", "0--0.5 s"),
        ("post_0p5_1s", "0.5--1 s"),
        ("post_1_2s", "1--2 s"),
        ("post_2_3s", "2--3 s"),
    )
    for key, label in labels:
        item = windows[key]
        lines.append(
            f"| {label} | {item['participant_useful_force_n']:.3f} | "
            f"{item['participant_positive_power_w']:.5f} | {item['robot_target_support_n']:.3f} | "
            f"{_pct(item['participant_positive_motion_share'])} | {_pct(item['within_20mm_fraction'])} | "
            f"{item['K_mean_n_per_m']:.1f} |"
        )
    lines.extend([
        "",
        "患者有效任务方向力从事件前的 2.486 N 降至前 0.5 秒的 1.374 N，0.5--1 秒为 1.290 N；患者正向功率也从 0.13190 W 降至 0.07224 W 和 0.04500 W。与此同时，机器人支持在前 0.5 秒基本不变，随后升至 6.950 N，并继续升至 7.308 和 8.613 N；K 也由减辅后的约 481 N/m逐步恢复到 612 N/m。任务在各后续窗口约 85.5%--96.1% 时间保持在 20 mm 内。",
        "",
        "这次实机响应表现为：A 发起减辅挑战后，操作者没有用更高的有效任务方向出力替代机器人支持，闭环随后重新增加辅助以维持任务。它验证了‘减辅后无患者替代贡献时恢复辅助’这一分支，而不是‘眼动提高患者参与’。",
        "",
        "## 证据判定",
        "",
        "当前数据支持两点：第一，A 的附加路径能在同一机械历史下选择比 B 更低的辅助；第二，当患者没有补上贡献时，控制器会重新增加辅助并大体维持任务。当前数据不支持把触发归因于真实眼动，也不支持患者参与提高，因为眼动有效样本不足且患者有效出力、正向功率均未上升。正式 G/S 对比要成立，运行入口必须先把无效眼动排除在 A 的输入之外，并记录预定事件标签；这属于后续程序修正，不在本次分析中修改。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    report = analyze()
    base = REPORT_ROOT / "STAGE5_ENGINEERING_AB_GAZE_PATIENT_RESPONSE_REANALYSIS_0815"
    base.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    base.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(base.with_suffix(".json"))
    print(base.with_suffix(".md"))


if __name__ == "__main__":
    main()
