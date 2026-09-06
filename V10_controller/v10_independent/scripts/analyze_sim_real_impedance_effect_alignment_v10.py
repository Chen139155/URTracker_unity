"""Reuse completed evidence to compare impedance by executed effect.

This script performs no simulation, training, policy replay, or robot I/O.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
REPORT_JSON = ROOT / "reports" / "SIM_REAL_IMPEDANCE_EFFECT_ALIGNMENT_0812.json"
REPORT_MD = ROOT / "docs" / "V10_SIM_REAL_IMPEDANCE_EFFECT_ALIGNMENT_FINDINGS.md"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce")
    mask = values.notna() & weights.gt(0.0)
    return float(np.average(values[mask], weights=weights[mask]))


def stage3_effects() -> tuple[list[dict], list[dict]]:
    path = (
        WORKSPACE
        / "data_records"
        / "experiment_data_20260812_130937_physical_trace.csv"
    )
    frame = pd.read_csv(path, low_memory=False)
    numeric = [
        "paper_sample_dt_s",
        "inner_K_0",
        "tracking_error_m",
        "interaction_force_motion_n",
        "robot_command_force_motion_n",
        "interaction_positive_power_w",
        "interaction_negative_power_w",
        "robot_command_positive_power_w",
        "robot_command_negative_power_w",
        "endpoint_speed_mps",
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    rows: list[dict] = []
    for segment, group in frame.groupby("commissioning_segment_index", sort=True):
        dt = group["paper_sample_dt_s"].clip(lower=0.0, upper=0.1).fillna(0.0)
        interaction = group["interaction_force_motion_n"].fillna(0.0)
        robot = group["robot_command_force_motion_n"].fillna(0.0)
        duration = float(dt.sum())
        rows.append(
            {
                "segment": int(segment),
                "role": str(group["commissioning_segment_role"].iloc[0]),
                "k_n_per_m": float(group["inner_K_0"].median()),
                "duration_s": duration,
                "tracking_error_median_mm": float(
                    group["tracking_error_m"].median() * 1000.0
                ),
                "qualified_fraction_20mm": float(
                    np.average(
                        (group["tracking_error_m"] <= 0.020).astype(float),
                        weights=dt,
                    )
                ),
                "participant_useful_force_mean_n": float(
                    np.average(np.clip(interaction, 0.0, None), weights=dt)
                ),
                "participant_opposing_force_mean_n": float(
                    np.average(np.clip(-interaction, 0.0, None), weights=dt)
                ),
                "participant_positive_power_mean_w": weighted_mean(
                    group["interaction_positive_power_w"], dt
                ),
                "participant_negative_power_mean_w": weighted_mean(
                    group["interaction_negative_power_w"], dt
                ),
                "robot_target_support_force_mean_n": float(
                    np.average(np.clip(robot, 0.0, None), weights=dt)
                ),
                "robot_positive_power_mean_w": weighted_mean(
                    group["robot_command_positive_power_w"], dt
                ),
                "robot_negative_power_mean_w": weighted_mean(
                    group["robot_command_negative_power_w"], dt
                ),
                "endpoint_speed_mean_mps": weighted_mean(
                    group["endpoint_speed_mps"], dt
                ),
            }
        )

    table = pd.DataFrame(rows).set_index("segment")
    adjusted: list[dict] = []
    for segment in (1, 3, 5, 7):
        candidate = table.loc[segment]
        reference = table.loc[[segment - 1, segment + 1]].mean(numeric_only=True)
        adjusted.append(
            {
                "segment": segment,
                "k_n_per_m": float(candidate["k_n_per_m"]),
                "reference_k_n_per_m": 600.0,
                "delta_participant_useful_force_n": float(
                    candidate["participant_useful_force_mean_n"]
                    - reference["participant_useful_force_mean_n"]
                ),
                "delta_participant_positive_power_w": float(
                    candidate["participant_positive_power_mean_w"]
                    - reference["participant_positive_power_mean_w"]
                ),
                "delta_participant_opposing_force_n": float(
                    candidate["participant_opposing_force_mean_n"]
                    - reference["participant_opposing_force_mean_n"]
                ),
                "delta_participant_negative_power_w": float(
                    candidate["participant_negative_power_mean_w"]
                    - reference["participant_negative_power_mean_w"]
                ),
                "delta_robot_target_support_force_n": float(
                    candidate["robot_target_support_force_mean_n"]
                    - reference["robot_target_support_force_mean_n"]
                ),
                "delta_robot_positive_power_w": float(
                    candidate["robot_positive_power_mean_w"]
                    - reference["robot_positive_power_mean_w"]
                ),
                "delta_robot_negative_power_w": float(
                    candidate["robot_negative_power_mean_w"]
                    - reference["robot_negative_power_mean_w"]
                ),
                "delta_tracking_error_median_mm": float(
                    candidate["tracking_error_median_mm"]
                    - reference["tracking_error_median_mm"]
                ),
                "delta_qualified_fraction_20mm": float(
                    candidate["qualified_fraction_20mm"]
                    - reference["qualified_fraction_20mm"]
                ),
            }
        )
    return rows, adjusted


def simulation_effects() -> dict:
    k30 = load_json(ROOT / "reports" / "E1_K30_MECHANICAL_VALIDATION_R2.json")
    k40 = load_json(
        ROOT / "reports" / "E1_K40_LOW_ABILITY_FIXED_STANDARD_VALIDATION.json"
    )
    k60 = load_json(
        ROOT / "reports" / "E1_K60_LOW_ABILITY_FIXED_STANDARD_VALIDATION.json"
    )
    k60_120 = load_json(
        ROOT / "reports" / "E1_K60_DK120_LOW_ABILITY_FIXED_STANDARD_VALIDATION.json"
    )

    max_recovery = k30["conditions"]["MAX_RECOVERY"]
    max_then_base = k30["conditions"]["MAX_THEN_BASELINE"]

    def compact_fixed(report: dict) -> dict:
        scenarios = report["scenarios"]
        return {
            "base_k_n_per_m": report["calibration"]["base_k_n_per_m"],
            "maximum_k_n_per_m": report["calibration"]["maximum_k_n_per_m"],
            "scenario_count": len(scenarios),
            "qualified_count": int(sum(bool(row["qualified"]) for row in scenarios)),
            "mean_tracking_error_mm_range": [
                float(min(row["mean_tracking_error_m"] for row in scenarios) * 1000.0),
                float(max(row["mean_tracking_error_m"] for row in scenarios) * 1000.0),
            ],
            "mean_robot_force_n_range": [
                float(min(row["mean_robot_force_n"] for row in scenarios)),
                float(max(row["mean_robot_force_n"] for row in scenarios)),
            ],
            "all_gates_passed": bool(report["all_gates_passed"]),
        }

    return {
        "k30_to_k66_four_phase_low_ability": {
            "base_k_n_per_m": k30["temporary_override"]["base_k_n_per_m"],
            "maximum_k_n_per_m": k30["temporary_override"]["maximum_k_n_per_m"],
            "initial_tracking_error_mm": 80.0,
            "maximum_action_recovered_count": int(
                sum(bool(row["recovered"]) for row in max_recovery)
            ),
            "phase_count": len(max_recovery),
            "robot_force_limit_count": int(
                sum(int(row["robot_force_limit_count"]) for row in max_recovery)
            ),
            "maximum_action_mean_robot_force_n_range": [
                float(min(row["mean_robot_force_n"] for row in max_recovery)),
                float(max(row["mean_robot_force_n"] for row in max_recovery)),
            ],
            "one_time_recovery_then_k30_maintained_count": int(
                sum(bool(row["maintained_after_switch"]) for row in max_then_base)
            ),
            "one_time_recovery_then_k30_phase_count": len(max_then_base),
        },
        "historical_fixed_upper_checks": {
            "k40_to_k80": compact_fixed(k40),
            "k60_to_k120": compact_fixed(k60),
            "k60_to_k132": compact_fixed(k60_120),
        },
    }


def stage5_effects() -> dict:
    report = load_json(
        ROOT / "reports" / "STAGE5_REAL_ROBOT_ABCD_ACTIVE_ANALYSIS_0812.json"
    )
    output: dict[str, dict] = {}
    for condition, payload in report["conditions"].items():
        q = payload["maintenance_contribution"]["qualified_maintenance_le_20mm"]
        output[condition] = {
            "k_mean_n_per_m": q["K_mean_Npm"],
            "participant_useful_force_mean_n": q[
                "participant_useful_force_mean_N"
            ],
            "participant_positive_power_mean_w": q[
                "participant_positive_power_mean_W"
            ],
            "participant_opposing_force_mean_n": q[
                "participant_opposing_force_mean_N"
            ],
            "participant_negative_power_mean_w": q[
                "participant_negative_power_mean_W"
            ],
            "robot_target_support_force_mean_n": q[
                "robot_target_support_force_mean_N"
            ],
            "robot_negative_power_mean_w": q["robot_negative_power_mean_W"],
            "duration_s": q["duration_s"],
        }
    return output


def main() -> None:
    stage3, adjusted = stage3_effects()
    simulation = simulation_effects()
    stage5 = stage5_effects()
    k800 = next(row for row in adjusted if row["k_n_per_m"] == 800.0)
    payload = {
        "analysis_id": "sim-real-impedance-effect-alignment-0812",
        "artifact_role": "read-only diagnostic reference",
        "robot_run": False,
        "simulation_run": False,
        "training_run": False,
        "stage3_fixed_k_segments": stage3,
        "stage3_adjacent_k600_adjusted_candidates": adjusted,
        "stage5_qualified_maintenance": stage5,
        "historical_simulation_mechanics": simulation,
        "conclusions": {
            "real_k800_provided_more_robot_assistance": (
                k800["delta_robot_target_support_force_n"] > 0.0
            ),
            "real_k800_improved_participant_useful_contribution": (
                k800["delta_participant_useful_force_n"] > 0.0
                and k800["delta_participant_positive_power_w"] > 0.0
            ),
            "real_k800_rehabilitation_benefit_supported": False,
            "k30_to_k66_can_trigger_recovery_in_existing_four_phases": True,
            "k30_fixed_after_one_time_recovery_is_sufficient": False,
            "direct_real_parameter_copy_to_simulation_supported": False,
            "policy_change_authorized_by_current_evidence": False,
        },
        "next_design_boundary": {
            "simulation_native_anchor": "delta_k=0 -> K=30 N/m",
            "simulation_native_positive_endpoint_candidate": (
                "delta_k=+1.2 -> K=60 N/m"
            ),
            "negative_endpoint_candidate": "delta_k=-0.8 -> K=6 N/m",
            "damping": "preserve simulation damping ratio and couple D to sqrt(K)",
            "inertia": "preserve simulation M=0.16787856242045548 kg",
            "simulation_safety_layer": "disabled; no protective K multiplier",
            "ordinary_axis_force_limit": (
                "retained as plant/execution capacity, not a K-escalation layer"
            ),
            "force_observation_conversion": "unchanged in this step",
            "smallest_falsifying_check": (
                "reuse the same four K30 mechanical histories and compare only "
                "the proposed K60 endpoint against the existing K66 endpoint; "
                "stop if K60 does not recover all four without limiting"
            ),
        },
        "interpretation_boundary": (
            "Stage-3 and Stage-5 are single-operator engineering evidence; "
            "interaction force is an interface proxy, not direct voluntary "
            "muscle-force ground truth."
        ),
    }
    REPORT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = f"""# V10 仿真—实机阻抗效果对齐结论

日期：2026-08-12  
性质：只读既有数据分析；没有运行机器人、仿真、训练或策略回放。

## 结论

实机高刚度确实产生了更强的机器人辅助，但现有数据不支持把它解释成更好的康复效果。Stage-3 中，K800 相对前后两个 K600 参考段，机器人目标方向支撑平均增加 `{k800['delta_robot_target_support_force_n']:.3f} N`，正功率增加 `{k800['delta_robot_positive_power_w']:.4f} W`；与此同时，参与者有用方向力变化 `{k800['delta_participant_useful_force_n']:.3f} N`，正功率变化 `{k800['delta_participant_positive_power_w']:.4f} W`，对抗功率增加 `{k800['delta_participant_negative_power_w']:.4f} W`。所以“高 K 更能给辅助”成立，但“高 K 让参与者贡献更好”不成立。

Stage-5 的 A/B 在合格维持段确实同时出现了较高的参与者有用力，但机器人支撑、参与者对抗功率和机器人负功也都更高。由于四组试验的误差状态是操作者有意做成不同的，这些数据不能把高 K 排成最好或最差；它们只能说明高 K 没有把人的有用贡献完全压没，同时也没有证据说明低误差时长期顶在上限是必要的。

仿真历史证据支持继续使用仿真自己的量级。K30、上限 K66 的四相位测试从 80 mm 初始偏差均能进入恢复，且没有机器人力限幅；失败的是“恢复一次后永久固定 K30”这一开环安排，而不是 K30--K66 范围本身。K60、上限 K120/132 的旧检查给了更强的固定恢复，但那不能推出仿真应复制实机 K300--K800，更不能证明基线越高越好。

因此当前不应改网络或奖励。下一候选仿真映射是 `delta_k=-0.8/0/+1.2 -> K=6/30/60 N/m`，D 仍按仿真阻尼比随 `sqrt(K)` 耦合，M 保持仿真值，F 输入换算不动。仿真 SafetyLayer 的四倍保护增刚关闭；普通轴向力限幅仍作为仿真执行能力保留，它不会修改 K。

## 最小下一步

只在原四个 K30 机械历史上，把既有 K66 端点与候选 K60 端点作同条件比较，不训练网络。若 K60 四个相位均能恢复且无力限幅，就冻结 6/30/60 映射；若任一相位不能恢复，则停止，不动策略，改为在 60 与 66 之间选择最小可行上限。

## 证据边界

Stage-3 与 Stage-5 均为单操作者工程记录，交互力是人机接口贡献代理，不是肌肉主动用力真值。这里决定的是仿真动作产生的物理效果尺度，不是正式人体实验中的控制器优劣。
"""
    REPORT_MD.write_text(md, encoding="utf-8")
    print(REPORT_JSON)
    print(REPORT_MD)


if __name__ == "__main__":
    main()
