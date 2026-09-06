"""Analyze the 2026-08-14 engineering A/B active real-robot runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "data_records"
REPORT_ROOT = ROOT / "reports"

RUNS = {
    "A": "experiment_data_20260814_191850_336773",
    "B": "experiment_data_20260814_192216_634646",
}

PHYSICAL_COLUMNS = (
    "python_monotonic_time_s",
    "paper_sample_dt_s",
    "stage_id",
    "outer_task_mode",
    "outer_selection_branch",
    "tracking_error_m",
    "K_0",
    "interaction_motion_positive_impulse_increment_n_s",
    "interaction_motion_negative_impulse_increment_n_s",
    "interaction_positive_work_increment_j",
    "interaction_negative_work_increment_j",
    "robot_normal_positive_impulse_increment_n_s",
    "robot_motion_positive_impulse_increment_n_s",
    "robot_positive_work_increment_j",
    "robot_negative_work_increment_j",
    "endpoint_speed_mps",
    "inner_rtde_sample_valid",
    "inner_command_send_ok",
    "inner_robot_loop_missed_deadline",
    "inner_robot_telemetry_drop_count",
    "interaction_force_protection_active",
)

DECISION_COLUMNS = (
    "outer_decision_index",
    "outer_task_mode",
    "outer_selection_branch",
    "outer_requested_delta_k",
    "outer_B_fallback_used",
    "outer_causally_beneficial_candidate_count",
    "outer_delayed_fallback_reason",
)

RECOVERY_BRANCHES = {
    "measured_recovery",
    "therapy_tracking_override",
    "therapy_tracking_override_increase_interrupt",
}

ERROR_BINS = (
    ("0-10 mm", 0.0, 0.010, False, False),
    ("10-20 mm", 0.010, 0.020, True, True),
    ("20-40 mm", 0.020, 0.040, False, True),
    (">40 mm", 0.040, float("inf"), False, False),
)


def weighted_quantile(values: pd.Series, weights: pd.Series, q: float) -> float:
    x = values.to_numpy(float)
    w = weights.to_numpy(float)
    valid = np.isfinite(x) & np.isfinite(w) & (w > 0.0)
    x = x[valid]
    w = w[valid]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cumulative = np.cumsum(w) - 0.5 * w
    cumulative /= np.sum(w)
    return float(np.interp(q, cumulative, x))


def summarize_physical(frame: pd.DataFrame) -> dict[str, float | int | None]:
    duration = float(frame["paper_sample_dt_s"].sum())
    if duration <= 0.0:
        return {"samples": 0, "duration_s": 0.0}

    participant_positive_impulse = float(
        frame["interaction_motion_positive_impulse_increment_n_s"].sum()
    )
    participant_negative_impulse = float(
        frame["interaction_motion_negative_impulse_increment_n_s"].sum()
    )
    robot_motion_positive_impulse = float(
        frame["robot_motion_positive_impulse_increment_n_s"].sum()
    )
    positive_motion_total = participant_positive_impulse + robot_motion_positive_impulse
    weights = frame["paper_sample_dt_s"]
    return {
        "samples": int(len(frame)),
        "duration_s": duration,
        "participant_useful_force_mean_n": participant_positive_impulse / duration,
        "participant_opposing_force_mean_n": participant_negative_impulse / duration,
        "participant_useful_impulse_n_s": participant_positive_impulse,
        "participant_opposing_impulse_n_s": participant_negative_impulse,
        "participant_positive_power_mean_w": float(
            frame["interaction_positive_work_increment_j"].sum()
        )
        / duration,
        "participant_positive_work_j": float(
            frame["interaction_positive_work_increment_j"].sum()
        ),
        "participant_negative_power_mean_w": float(
            frame["interaction_negative_work_increment_j"].sum()
        )
        / duration,
        "robot_target_support_force_mean_n": float(
            frame["robot_normal_positive_impulse_increment_n_s"].sum()
        )
        / duration,
        "robot_target_support_impulse_n_s": float(
            frame["robot_normal_positive_impulse_increment_n_s"].sum()
        ),
        "robot_motion_support_impulse_n_s": robot_motion_positive_impulse,
        "robot_positive_power_mean_w": float(frame["robot_positive_work_increment_j"].sum())
        / duration,
        "robot_positive_work_j": float(frame["robot_positive_work_increment_j"].sum()),
        "robot_negative_power_mean_w": float(frame["robot_negative_work_increment_j"].sum())
        / duration,
        "participant_share_positive_motion": (
            participant_positive_impulse / positive_motion_total
            if positive_motion_total > 1e-12
            else None
        ),
        "tracking_error_median_mm": 1000.0
        * weighted_quantile(frame["tracking_error_m"], weights, 0.50),
        "K_mean_n_per_m": float(np.average(frame["K_0"], weights=weights)),
        "K_p10_n_per_m": weighted_quantile(frame["K_0"], weights, 0.10),
        "K_median_n_per_m": weighted_quantile(frame["K_0"], weights, 0.50),
        "K_p90_n_per_m": weighted_quantile(frame["K_0"], weights, 0.90),
        "K800_occupancy": float(np.average(np.isclose(frame["K_0"], 800.0), weights=weights)),
        "speed_median_mps": weighted_quantile(frame["endpoint_speed_mps"], weights, 0.50),
        "speed_p95_mps": weighted_quantile(frame["endpoint_speed_mps"], weights, 0.95),
    }


def select_error_bin(
    frame: pd.DataFrame,
    low: float,
    high: float,
    include_low: bool,
    include_high: bool,
) -> pd.DataFrame:
    lower = frame["tracking_error_m"] >= low if include_low else frame["tracking_error_m"] > low
    if low == 0.0:
        lower = frame["tracking_error_m"] >= 0.0
    upper = frame["tracking_error_m"] <= high if include_high else frame["tracking_error_m"] < high
    if np.isinf(high):
        upper = pd.Series(True, index=frame.index)
    return frame.loc[lower & upper].copy()


def summarize_decisions(frame: pd.DataFrame, condition: str) -> dict[str, Any]:
    frame = frame.sort_values("outer_decision_index").reset_index(drop=True)
    recovery = frame[frame["outer_selection_branch"].isin(RECOVERY_BRANCHES)].copy()
    ordinary = frame[
        (frame["outer_task_mode"] == "therapy")
        & ~frame["outer_selection_branch"].isin(RECOVERY_BRANCHES)
    ].copy()

    recovery_mask = frame["outer_selection_branch"].isin(RECOVERY_BRANCHES).to_numpy()
    actions = frame["outer_requested_delta_k"].to_numpy(float)
    starts = np.flatnonzero(recovery_mask & np.r_[True, ~recovery_mask[:-1]])
    later_starts = [int(index) for index in starts if index > 0]
    starts_with_headroom = [index for index in later_starts if actions[index - 1] < 1.2 - 1e-9]
    renewed = [index for index in starts_with_headroom if actions[index] > actions[index - 1] + 1e-9]

    quantile_levels = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
    result: dict[str, Any] = {
        "decision_count": int(len(frame)),
        "overall_exact_upper_fraction": float(np.mean(np.isclose(actions, 1.2))),
        "ordinary_therapy": {
            "count": int(len(ordinary)),
            "delta_k_quantiles": {
                str(level): float(value)
                for level, value in zip(
                    quantile_levels,
                    ordinary["outer_requested_delta_k"].quantile(quantile_levels),
                    strict=True,
                )
            },
            "exact_upper_fraction": float(
                np.mean(np.isclose(ordinary["outer_requested_delta_k"], 1.2))
            ),
            "exact_lower_fraction": float(
                np.mean(np.isclose(ordinary["outer_requested_delta_k"], -0.8))
            ),
        },
        "recovery": {
            "count": int(len(recovery)),
            "exact_upper_fraction": float(
                np.mean(np.isclose(recovery["outer_requested_delta_k"], 1.2))
            ),
            "later_episode_count": len(later_starts),
            "episodes_after_real_headroom": len(starts_with_headroom),
            "episodes_with_renewed_assistance": len(renewed),
        },
    }
    if condition == "A":
        reasons = frame["outer_delayed_fallback_reason"].fillna("missing").value_counts()
        selected = int((frame["outer_delayed_fallback_reason"] == "selected_processed_gaze_reduction").sum())
        result["gaze"] = {
            "selected_controlled_reductions": selected,
            "selected_fraction": selected / len(frame),
            "B_fallback_count": int(frame["outer_B_fallback_used"].fillna(False).astype(bool).sum()),
            "positive_causal_benefit_candidate_decisions": int(
                (frame["outer_causally_beneficial_candidate_count"].fillna(0) > 0).sum()
            ),
            "fallback_reason_counts": {str(key): int(value) for key, value in reasons.items()},
        }
    return result


def analyze_run(condition: str, base: str) -> dict[str, Any]:
    paths = {
        name: DATA_ROOT / f"{base}_{suffix}"
        for name, suffix in {
            "physical": "physical_trace.csv",
            "decision": "decision_trace.csv",
            "events": "events.csv",
            "manifest": "manifest.json",
            "status": "run_status.json",
            "inventory": "inventory.json",
        }.items()
    }
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    status = json.loads(paths["status"].read_text(encoding="utf-8"))
    if manifest["outer_condition"] != condition or manifest["outer_runtime_mode"] != "active":
        raise ValueError(f"{condition}: condition or runtime mode mismatch")
    if status["status"] != "complete":
        raise ValueError(f"{condition}: run is not complete")

    physical = pd.read_csv(paths["physical"], usecols=list(PHYSICAL_COLUMNS))
    decisions = pd.read_csv(paths["decision"], usecols=list(DECISION_COLUMNS))
    if not physical["python_monotonic_time_s"].is_monotonic_increasing:
        raise ValueError(f"{condition}: non-monotonic physical trace")
    physical["trial_time_s"] = (
        physical["python_monotonic_time_s"] - physical["python_monotonic_time_s"].iloc[0]
    )

    sustained = physical.loc[physical["trial_time_s"] >= 15.0].copy()
    qualified = sustained.loc[
        (sustained["tracking_error_m"] <= 0.020)
        & (sustained["outer_task_mode"] == "therapy")
        & ~sustained["outer_selection_branch"].isin(RECOVERY_BRANCHES)
    ].copy()
    recovery = sustained.loc[sustained["outer_selection_branch"].isin(RECOVERY_BRANCHES)].copy()
    common_stage = physical.loc[physical["stage_id"] == 1].copy()
    common_qualified = common_stage.loc[
        (common_stage["trial_time_s"] >= 15.0)
        & (common_stage["tracking_error_m"] <= 0.020)
        & (common_stage["outer_task_mode"] == "therapy")
        & ~common_stage["outer_selection_branch"].isin(RECOVERY_BRANCHES)
    ].copy()

    error_strata = {
        label: summarize_physical(select_error_bin(sustained, low, high, include_low, include_high))
        for label, low, high, include_low, include_high in ERROR_BINS
    }
    stage_durations = {
        str(int(stage)): float(group["paper_sample_dt_s"].sum())
        for stage, group in physical.groupby("stage_id")
    }
    return {
        "artifact_base": str(DATA_ROOT / base),
        "record_key": manifest["record_key"],
        "run_tag": manifest["run_tag"],
        "integrity": {
            "status": status["status"],
            "runtime_stop_reason": manifest["runtime_stop_reason"],
            "runtime_exception": manifest["runtime_exception"],
            "robot_shutdown_error": manifest["robot_shutdown_error"],
            "physical_rows": int(len(physical)),
            "decision_rows": int(len(decisions)),
            "all_rtde_samples_valid": bool(physical["inner_rtde_sample_valid"].all()),
            "all_robot_command_sends_valid": bool(physical["inner_command_send_ok"].all()),
            "force_protection_rows": int(physical["interaction_force_protection_active"].sum()),
            "inner_missed_deadline_rows": int(physical["inner_robot_loop_missed_deadline"].sum()),
            "maximum_telemetry_drop_count": int(physical["inner_robot_telemetry_drop_count"].max()),
        },
        "stage_duration_s": stage_durations,
        "full_trial": summarize_physical(physical),
        "qualified_maintenance": summarize_physical(qualified),
        "recovery_post_15s": summarize_physical(recovery),
        "common_stage1_qualified_maintenance": summarize_physical(common_qualified),
        "post_15s_error_strata": error_strata,
        "decisions": summarize_decisions(decisions, condition),
    }


def markdown(report: dict[str, Any]) -> str:
    a = report["conditions"]["A"]
    b = report["conditions"]["B"]
    qa = a["qualified_maintenance"]
    qb = b["qualified_maintenance"]
    ra = a["recovery_post_15s"]
    rb = b["recovery_post_15s"]
    da = a["decisions"]
    db = b["decisions"]

    lines = [
        "# 2026-08-14 Engineering A/B Active Real-Robot Findings",
        "",
        "## Scope",
        "",
        "These are two sequential single-operator engineering runs with deliberately varied tracking states. Tracking error is used for phase/state stratification, not controller ranking. Interaction force and work are participant-interface contribution proxies, not voluntary muscle-force ground truth. No population-level or inferential A-over-B claim is made.",
        "",
        "## Integrity",
        "",
        "| Condition | Physical rows | Decisions | Duration (s) | Stage 1 / 3 (s) | RTDE valid | Command sends valid | Protection | Telemetry drops | Missed deadlines |",
        "|---|---:|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for condition, item in (("A", a), ("B", b)):
        integrity = item["integrity"]
        lines.append(
            f"| {condition} | {integrity['physical_rows']} | {integrity['decision_rows']} | "
            f"{item['full_trial']['duration_s']:.3f} | {item['stage_duration_s'].get('1', 0):.3f} / "
            f"{item['stage_duration_s'].get('3', 0):.3f} | {integrity['all_rtde_samples_valid']} | "
            f"{integrity['all_robot_command_sends_valid']} | {integrity['force_protection_rows']} | "
            f"{integrity['maximum_telemetry_drop_count']} | {integrity['inner_missed_deadline_rows']} |"
        )

    lines.extend([
        "",
        "## Full-Trial Time-Normalized Description",
        "",
        "The runs have different lengths, so forces and powers below are time-normalized means; total work remains absolute and is not used to rank unequal trials.",
        "",
        "| Condition | Duration (s) | Participant useful / opposing force (N) | Participant positive power / work (W / J) | Robot target support (N) | Robot positive power / work (W / J) | Participant positive-motion share | Error median (mm) | Speed median / P95 (m/s) | Mean K (N/m) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for condition, item in (("A", a["full_trial"]), ("B", b["full_trial"])):
        lines.append(
            f"| {condition} | {item['duration_s']:.3f} | {item['participant_useful_force_mean_n']:.3f} / "
            f"{item['participant_opposing_force_mean_n']:.3f} | {item['participant_positive_power_mean_w']:.5f} / "
            f"{item['participant_positive_work_j']:.5f} | {item['robot_target_support_force_mean_n']:.3f} | "
            f"{item['robot_positive_power_mean_w']:.5f} / {item['robot_positive_work_j']:.5f} | "
            f"{100*item['participant_share_positive_motion']:.2f}% | {item['tracking_error_median_mm']:.2f} | "
            f"{item['speed_median_mps']:.5f} / {item['speed_p95_mps']:.5f} | {item['K_mean_n_per_m']:.2f} |"
        )
    fa = a["full_trial"]
    fb = b["full_trial"]
    lines.extend([
        "",
        f"Descriptive A-minus-B full-trial differences are {fa['participant_useful_force_mean_n']-fb['participant_useful_force_mean_n']:+.3f} N participant useful force, {fa['participant_positive_power_mean_w']-fb['participant_positive_power_mean_w']:+.5f} W participant positive power, {fa['robot_target_support_force_mean_n']-fb['robot_target_support_force_mean_n']:+.3f} N robot target support, and {100*(fa['participant_share_positive_motion']-fb['participant_share_positive_motion']):+.2f} percentage points participant share. These reflect deliberately different state histories and durations, not a controller effect estimate.",
        "",
        "## Qualified Maintenance",
        "",
        "Definition: trial time >=15 s, error <=20 mm, therapy mode, excluding recovery/confirmation override branches.",
        "",
        "| Condition | Covered time (s) | Participant useful force / impulse (N / N s) | Participant opposing force (N) | Participant positive power / work (W / J) | Robot target support / impulse (N / N s) | Robot positive power / work (W / J) | Participant positive-motion share | Mean K (N/m) | K P10 / median / P90 | K800 occupancy | Speed median / P95 (m/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for condition, item in (("A", qa), ("B", qb)):
        lines.append(
            f"| {condition} | {item['duration_s']:.3f} | {item['participant_useful_force_mean_n']:.3f} / "
            f"{item['participant_useful_impulse_n_s']:.3f} | "
            f"{item['participant_opposing_force_mean_n']:.3f} | {item['participant_positive_power_mean_w']:.5f} / "
            f"{item['participant_positive_work_j']:.5f} | {item['robot_target_support_force_mean_n']:.3f} / "
            f"{item['robot_target_support_impulse_n_s']:.3f} | {item['robot_positive_power_mean_w']:.5f} / "
            f"{item['robot_positive_work_j']:.5f} | "
            f"{100*item['participant_share_positive_motion']:.2f}% | {item['K_mean_n_per_m']:.2f} | "
            f"{item['K_p10_n_per_m']:.2f} / {item['K_median_n_per_m']:.2f} / {item['K_p90_n_per_m']:.2f} | "
            f"{100*item['K800_occupancy']:.2f}% | {item['speed_median_mps']:.5f} / {item['speed_p95_mps']:.5f} |"
        )
    lines.extend([
        "",
        f"Descriptively, A minus B is {qa['participant_useful_force_mean_n']-qb['participant_useful_force_mean_n']:+.3f} N useful participant force, {qa['participant_positive_power_mean_w']-qb['participant_positive_power_mean_w']:+.5f} W participant positive power, {qa['robot_target_support_force_mean_n']-qb['robot_target_support_force_mean_n']:+.3f} N robot target support, and {100*(qa['participant_share_positive_motion']-qb['participant_share_positive_motion']):+.2f} percentage points participant share. A also has more opposing interaction, so additional interaction must not all be called beneficial.",
        "",
        "## Common First-Stage Window",
        "",
        "Stage 1 lasted approximately 60 s in both runs. Applying the same post-15-s qualified-maintenance definition gives the closest available descriptive window, although the hand-generated state histories were still not paired.",
        "",
        "| Condition | Qualified time (s) | Participant useful force (N) | Participant positive power (W) | Robot target support (N) | Participant share | Mean K (N/m) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for condition, item in (
        ("A", a["common_stage1_qualified_maintenance"]),
        ("B", b["common_stage1_qualified_maintenance"]),
    ):
        lines.append(
            f"| {condition} | {item['duration_s']:.3f} | {item['participant_useful_force_mean_n']:.3f} | "
            f"{item['participant_positive_power_mean_w']:.5f} | {item['robot_target_support_force_mean_n']:.3f} | "
            f"{100*item['participant_share_positive_motion']:.2f}% | {item['K_mean_n_per_m']:.2f} |"
        )
    lines.extend([
        "",
        "## Recovery And Re-Engagement",
        "",
        "| Condition | Recovery time after 15 s (s) | Mean K (N/m) | K800 occupancy | Robot target support (N) | Participant useful force (N) | Later recovery episodes | Episodes after real headroom | Renewed assistance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| A | {ra['duration_s']:.3f} | {ra['K_mean_n_per_m']:.2f} | {100*ra['K800_occupancy']:.2f}% | {ra['robot_target_support_force_mean_n']:.3f} | {ra['participant_useful_force_mean_n']:.3f} | {da['recovery']['later_episode_count']} | {da['recovery']['episodes_after_real_headroom']} | {da['recovery']['episodes_with_renewed_assistance']} |",
        f"| B | {rb['duration_s']:.3f} | {rb['K_mean_n_per_m']:.2f} | {100*rb['K800_occupancy']:.2f}% | {rb['robot_target_support_force_mean_n']:.3f} | {rb['participant_useful_force_mean_n']:.3f} | {db['recovery']['later_episode_count']} | {db['recovery']['episodes_after_real_headroom']} | {db['recovery']['episodes_with_renewed_assistance']} |",
        "",
        "High K is concentrated in the recovery route, where high assistance is expected. Both controllers repeatedly left high assistance in therapy and then increased assistance again after later deterioration; this is the required closed-loop AAN cycle rather than one-time recovery followed by a fixed baseline.",
        "",
        "## Action Distributions",
        "",
        "| Condition | Overall exact +1.2 | Ordinary therapy count | Ordinary min / P10 / P25 / median / P75 / P90 / max | Ordinary exact +1.2 | Ordinary exact -0.8 | Recovery exact +1.2 |",
        "|---|---:|---:|---|---:|---:|---:|",
    ])
    for condition, item in (("A", da), ("B", db)):
        ordinary = item["ordinary_therapy"]
        q = ordinary["delta_k_quantiles"]
        qtext = " / ".join(f"{q[str(level)]:.4f}" for level in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        lines.append(
            f"| {condition} | {100*item['overall_exact_upper_fraction']:.2f}% | {ordinary['count']} | "
            f"{qtext} | {100*ordinary['exact_upper_fraction']:.2f}% | "
            f"{100*ordinary['exact_lower_fraction']:.2f}% | {100*item['recovery']['exact_upper_fraction']:.2f}% |"
        )

    lines.extend([
        "",
        "The overall median or upper-bound occupancy alone would be misleading because recovery occupies much of both runs. On the ordinary therapy branch neither controller selected exact +1.2, while recovery used the upper boundary about 90% of the time.",
        "",
        "## State Coverage",
        "",
        "| Condition | 0-10 mm | 10-20 mm | 20-40 mm | >40 mm |",
        "|---|---:|---:|---:|---:|",
    ])
    for condition, item in (("A", a), ("B", b)):
        strata = item["post_15s_error_strata"]
        lines.append(
            f"| {condition} | {strata['0-10 mm']['duration_s']:.2f} s | "
            f"{strata['10-20 mm']['duration_s']:.2f} s | {strata['20-40 mm']['duration_s']:.2f} s | "
            f"{strata['>40 mm']['duration_s']:.2f} s |"
        )
    lines.extend([
        "",
        "Both runs cover all four error strata. B's >40 mm coverage is only about two seconds, so that cell is engineering coverage rather than strong comparative evidence.",
        "",
        "## Gaze Use In A",
        "",
        f"A selected {da['gaze']['selected_controlled_reductions']} gaze-conditioned controlled reductions out of {da['decision_count']} decisions ({100*da['gaze']['selected_fraction']:.2f}%) and used the frozen B fallback on {da['gaze']['B_fallback_count']} decisions. This demonstrates selective gaze-dependent assistance allocation while preserving B for most decisions; one sequential operator run cannot establish a population-level A superiority effect.",
        "",
        "## Supported Conclusion",
        "",
        "The two runs are technically complete and show clinically relevant closed-loop structure: high assistance during recovery, substantial assistance headroom during qualified maintenance, active participant-interface contribution, and renewed assistance after genuine prior withdrawal. A additionally changes a small, targeted subset of decisions using gaze. The data support proceeding with the planned counterbalanced participant experiment, but not an inferential A>B claim from these two engineering trials.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    report: dict[str, Any] = {
        "analysis_id": "engineering-real-robot-active-ab-20260814",
        "scope": "single-operator sequential engineering runs; descriptive only",
        "primary_outcome": "participant useful task-direction contribution during qualified maintenance",
        "tracking_role": "state coverage and stratification, not controller ranking",
        "force_boundary": "participant-interface contribution proxy, not voluntary muscle-force ground truth",
        "conditions": {
            condition: analyze_run(condition, base) for condition, base in RUNS.items()
        },
    }
    output_base = REPORT_ROOT / "STAGE5_REAL_ROBOT_ENGINEERING_AB_ACTIVE_ANALYSIS_0814"
    output_base.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    output_base.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(output_base.with_suffix(".json"))
    print(output_base.with_suffix(".md"))


if __name__ == "__main__":
    main()
