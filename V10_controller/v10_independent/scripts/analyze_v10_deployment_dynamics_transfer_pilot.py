"""Diagnose the stopped deployment-dynamics mechanics check without rerunning it."""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "reports" / "E5_V10_DEPLOYMENT_DYNAMICS_TRANSFER_PILOT"
PHYSICAL = PILOT / "mechanics" / "physical.jsonl.gz"
DECISIONS = PILOT / "mechanics" / "decision.jsonl.gz"
REPORT = PILOT / "diagnosis.json"
FINDINGS = ROOT / "docs" / "V10_DEPLOYMENT_DYNAMICS_TRANSFER_PILOT_FINDINGS.md"
REAL_ROOT = ROOT.parent / "data_records"
REAL_RUNS = {
    "A": "experiment_data_20260812_195649_979579_physical_trace.csv",
    "B": "experiment_data_20260812_200002_149679_physical_trace.csv",
    "C": "experiment_data_20260812_194136_986306_physical_trace.csv",
    "D": "experiment_data_20260812_192231_554162_physical_trace.csv",
}


def _read_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _vector(rows: list[dict], key: str) -> np.ndarray:
    return np.asarray([row[key] for row in rows], dtype=np.float64)


def _norm(rows: list[dict], key: str) -> np.ndarray:
    return np.linalg.norm(_vector(rows, key), axis=1)


def _simulation_action_summary(
    physical: list[dict], decisions: list[dict], residual: float
) -> dict:
    episode_ids = {
        int(row["episode_index"])
        for row in decisions
        if np.isclose(row["requested_delta_k"], residual)
    }
    rows = [row for row in physical if int(row["episode_index"]) in episode_ids]
    applied_force = _vector(rows, "robot_applied_force_xy_n")
    applied_k = _vector(rows, "applied_k_n_per_m")[:, 0]
    interaction_force = _norm(rows, "interaction_force_xy_n")
    summaries = {}
    for name, field in (
        ("position", "robot_position_force_xy_n"),
        ("damping", "robot_damping_force_xy_n"),
        ("inertia", "robot_inertia_force_xy_n"),
        ("pre_limit", "robot_pre_limit_force_xy_n"),
        ("applied", "robot_applied_force_xy_n"),
    ):
        values = _norm(rows, field)
        summaries[f"{name}_force_norm_median_n"] = float(np.median(values))
        summaries[f"{name}_force_norm_p95_n"] = float(np.quantile(values, 0.95))
    summaries.update(
        {
            "physical_sample_count": len(rows),
            "axis_force_limit_fraction": float(
                np.mean([bool(row["robot_force_limited"]) for row in rows])
            ),
            "force_rate_limit_fraction": float(
                np.mean([bool(row["robot_force_rate_limited"]) for row in rows])
            ),
            "either_axis_at_15n_fraction": float(
                np.mean(np.any(np.isclose(np.abs(applied_force), 15.0), axis=1))
            ),
            "interaction_force_ge_30n_fraction": float(np.mean(interaction_force >= 30.0)),
            "applied_k_median_n_per_m": float(np.median(applied_k)),
            "applied_k_p95_n_per_m": float(np.quantile(applied_k, 0.95)),
            "applied_k_max_n_per_m": float(np.max(applied_k)),
            "applied_k_outside_300_800_fraction": float(
                np.mean((applied_k < 300.0 - 1e-9) | (applied_k > 800.0 + 1e-9))
            ),
            "safety_state_counts": dict(Counter(row["safety_state"] for row in rows)),
            "safety_reason_counts": dict(
                Counter(str(row["safety_trigger_reason"]) for row in rows)
            ),
        }
    )
    return summaries


def _qualified_block_summary(decisions: list[dict], residual: float) -> dict:
    rows = [
        row
        for row in decisions
        if np.isclose(row["requested_delta_k"], residual)
        and float(row["block_median_tracking_error_m"]) <= 0.020
    ]
    session_values: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        session_values[int(row["episode_index"])].append(
            float(row["block_mean_robot_task_support_n"])
        )
    return {
        "qualified_block_count": len(rows),
        "qualified_duration_seconds": len(rows) * 0.5,
        "robot_task_support_mean_n": float(
            np.mean([row["block_mean_robot_task_support_n"] for row in rows])
        ),
        "robot_task_support_equal_session_mean_n": float(
            np.mean([np.mean(values) for values in session_values.values()])
        ),
        "patient_task_support_mean_n": float(
            np.mean([row["block_mean_patient_active_task_support_n"] for row in rows])
        ),
        "robot_positive_power_mean_w": float(
            np.mean([row["block_robot_task_positive_work_j"] / 0.5 for row in rows])
        ),
        "patient_positive_power_mean_w": float(
            np.mean([row["block_patient_active_task_positive_work_j"] / 0.5 for row in rows])
        ),
        "patient_support_share_mean": float(
            np.mean([row["block_patient_active_support_share_by_impulse"] for row in rows])
        ),
    }


def _real_summary(path: Path) -> dict:
    frame = pd.read_csv(path, low_memory=False)
    inertia = frame[
        ["inner_inertia_force_x_n", "inner_inertia_force_y_n", "inner_inertia_force_z_n"]
    ].apply(pd.to_numeric, errors="coerce").to_numpy()
    pre_limit = frame[
        ["inner_pre_limit_force_x_n", "inner_pre_limit_force_y_n", "inner_pre_limit_force_z_n"]
    ].apply(pd.to_numeric, errors="coerce").to_numpy()
    k = pd.to_numeric(frame["inner_K_0"], errors="coerce").to_numpy()
    rate = frame["inner_force_rate_limited"].astype(str).str.lower().isin(("true", "1"))
    return {
        "physical_sample_count": int(len(frame)),
        "inertia_force_norm_median_n": float(np.nanmedian(np.linalg.norm(inertia, axis=1))),
        "inertia_force_norm_p95_n": float(np.nanquantile(np.linalg.norm(inertia, axis=1), 0.95)),
        "inertia_force_norm_max_n": float(np.nanmax(np.linalg.norm(inertia, axis=1))),
        "pre_limit_force_norm_median_n": float(np.nanmedian(np.linalg.norm(pre_limit, axis=1))),
        "pre_limit_force_norm_p95_n": float(np.nanquantile(np.linalg.norm(pre_limit, axis=1), 0.95)),
        "force_rate_limit_fraction": float(rate.mean()),
        "k_min_n_per_m": float(np.nanmin(k)),
        "k_max_n_per_m": float(np.nanmax(k)),
    }


def run() -> dict:
    physical = _read_jsonl(PHYSICAL)
    decisions = _read_jsonl(DECISIONS)
    simulation = {
        str(residual): _simulation_action_summary(physical, decisions, residual)
        for residual in (-0.8, 0.0, 1.2)
    }
    qualified = {
        str(residual): _qualified_block_summary(decisions, residual)
        for residual in (-0.8, 0.0, 1.2)
    }
    real = {
        condition: _real_summary(REAL_ROOT / filename)
        for condition, filename in REAL_RUNS.items()
    }
    low_low = [
        row
        for row in decisions
        if row["cell_key"] == "ability=0.20|branch=persistent_low"
        and np.isclose(row["requested_delta_k"], 1.2)
    ]
    low_low_qualified = [
        int(row["decision_index"])
        for row in low_low
        if row["block_median_tracking_error_m"] <= 0.020
    ]
    result = {
        "status": "mechanics_failed_training_not_started",
        "source_report": str((PILOT / "report.json").resolve()),
        "simulation_by_residual": simulation,
        "qualified_block_rates_by_residual": qualified,
        "real_active_run_reference": real,
        "low_ability_persistent_low_high_action": {
            "qualified_decision_indices": low_low_qualified,
            "final_block_median_tracking_error_m": float(
                low_low[-1]["block_median_tracking_error_m"]
            ),
            "qualification_was_not_maintained": bool(
                low_low_qualified and low_low_qualified[-1] < len(low_low) - 1
            ),
        },
        "causal_diagnosis": {
            "primary": (
                "The deployment simulator activated a large inertia-force path that "
                "is absent in the retained active real-robot traces."
            ),
            "secondary": (
                "The legacy simulation safety layer temporarily multiplied stiffness "
                "above the approved K300--K800 deployment envelope."
            ),
            "metric_correction": (
                "Total qualified impulse conflated support rate with qualified exposure; "
                "per-time qualified robot support did not increase at the high action."
            ),
        },
        "authorized_next_step": None,
        "proposed_smallest_correction_requiring_approval": [
            "Keep the approved K300/K450/K800 mapping, damping law, 15 N axis limit, and 200 N/s rate limit.",
            "Match the observed real inner loop by disabling the acceleration-error inertia force in this transfer simulator while still recording nominal M=100.",
            "Disable the simulation-only protective K multiplication; retain the physical force and rate limits and stop on true numerical failure.",
            "Re-run only the same 27-session mechanics check, evaluating qualified robot substitution as a rate within actually qualified blocks and requiring low-ability persistent-low recovery to be maintained rather than touched once.",
        ],
    }
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    FINDINGS.write_text(
        """# V10 实机动力学迁移小试结果

日期：2026-08-12  
状态：第一层机械检查失败后停止；18 回合迁移训练和 9 回合冻结验证均未启动。

## 结论

27 个固定动作会话均完整结束，数值、决策轨迹和物理轨迹也全部保存；失败来自机械语义不一致，而不是网络、奖励或患者模型。把实机名义参数 M=100 直接放进当前仿真阻抗公式后，仿真的惯性力中位数约为 470--493 N，95 分位约为 747--749 N，三个动作下的 15 N 轴限幅均覆盖全部物理采样，力变化率限制覆盖 99.97%--100% 的采样。相反，四组已保留主动实机记录中的惯性力恒为 0 N，力变化率限制仅占约 0.02%--0.30%。因此，这次仿真没有复现实机实际执行后果，而是额外打开了一个实机记录中没有生效的大惯性力通道。

仿真原有安全层还在交互力超过 30 N 时把刚度临时提高四倍，导致三档会话的实际刚度分别最高达到 1200、1800 和 2700 N/m，超出了已经批准的 K300--K800 部署范围；当前实机 A/B/C/D 内环没有这种增刚路径。这进一步污染了动作与物理后果之间的对应关系。

原报告中“高动作在合格阶段具有更高机器人替代代价”只比较了累计冲量。高动作让系统落入合格块的总时长更长，因此累计冲量更大；按实际合格块的单位时间重新计算后，三档动作的等会话机器人任务方向支撑均值依次约为 2.53、2.40 和 2.13 N，并未随动作升高。低能力、持续低参与患者在 +1.2 下仅于第 13--15 个决策块短暂进入 20 mm，最后一个块的中位误差又达到 238.6 mm，所以“曾经进入一次容差”也不能解释为整段恢复成功。

## 下一步边界

当前结果已经足以停止训练，不需要继续调整网络、回报或患者。最小后续修正应只对齐内环执行语义：保留 K300/K450/K800、阻尼律、15 N 轴限幅和 200 N/s 力变化率；使迁移仿真的惯性项与实机已记录的零惯性力路径一致；删除仿真独有的四倍保护增刚。然后只重跑同一组 27 会话，并用实际合格块内的单位时间支撑/功率判断机器人替代，同时要求低能力持续低参与患者恢复后能够维持，而不是只碰到一次 20 mm。该修正改变仿真机制，尚未获得作者批准。
""",
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"], "diagnosis": result["causal_diagnosis"]}, ensure_ascii=False))
