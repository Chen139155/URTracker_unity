"""Reference-style gaze-distribution and gaze-triggered response previews.

The gaze-distribution visual grammar follows the operator-provided example:
target trajectory, representative gaze trajectory, gaze samples, warm density
contours, and a compact metric inset.  The response figure uses every
separated normal-task onset where Full actually changed its residual relative
to the recorded same-history No-gaze baseline.  Events are first aggregated
within participant, then across participants.

These are preview artifacts only and do not replace manuscript figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


ROOT = Path(r"D:/RL")
PROJECT = ROOT / "v10_independent"
DATA = ROOT / "data_records"
REPORT = PROJECT / "reports/V10_FORMAL_P01_P08_N8_ANALYSIS_0828.json"
NORMAL = PROJECT / "reports/V10_FORMAL_N8_NORMAL_TASK_METRICS_0828.csv"
OUT = ROOT / "figures/formal_n8_gaze_evidence_reference_style_0830"

ORDER = ["A", "B", "C", "D"]
LABELS = {"A": "Full", "B": "No-gaze", "C": "Rule", "D": "Fixed"}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def selected() -> pd.DataFrame:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    return pd.DataFrame(report["selected_records"])


def path(run_id: str, kind: str) -> Path:
    return DATA / f"experiment_data_{run_id}_{kind}_trace.csv"


def normal_mask(frame: pd.DataFrame) -> pd.Series:
    code = frame.get("experiment_event_code", pd.Series("", index=frame.index)).astype(str).str.upper()
    phase = frame.get("experiment_phase", pd.Series("", index=frame.index)).astype(str).str.lower()
    marker = frame.get("experiment_marker_visible", pd.Series(False, index=frame.index)).astype("boolean").fillna(False)
    return ~code.isin(["G", "S"]) & ~phase.str.contains("event_g|event_s", regex=True) & ~marker


def load_gaze(selected_runs: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "target_x",
        "target_y",
        "Gaze_x",
        "Gaze_y",
        "gaze_sample_valid",
        "experiment_event_code",
        "experiment_phase",
        "experiment_marker_visible",
    ]
    parts = []
    for row in selected_runs.itertuples(index=False):
        frame = pd.read_csv(path(str(row.run_id), "physical"), usecols=lambda c: c in cols, low_memory=False)
        frame = frame[normal_mask(frame)]
        frame = frame[frame.gaze_sample_valid.astype("boolean").fillna(False)].copy()
        for col in ["target_x", "target_y", "Gaze_x", "Gaze_y"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame = frame.dropna(subset=["target_x", "target_y", "Gaze_x", "Gaze_y"])
        frame["participant"] = row.participant
        frame["condition"] = row.condition
        frame["target_phase"] = np.mod(np.arctan2(frame.target_y, frame.target_x), 2 * np.pi)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def equal_participant_density(frame: pd.DataFrame, edges: np.ndarray) -> np.ndarray:
    densities = []
    for _, group in frame.groupby("participant"):
        hist, _, _ = np.histogram2d(group.Gaze_x, group.Gaze_y, bins=(edges, edges))
        if hist.sum() > 0:
            densities.append(hist / hist.sum())
    density = np.mean(densities, axis=0)
    return gaussian_filter(density, sigma=1.25)


def phase_trajectory(frame: pd.DataFrame, n_bins: int = 96) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(0, 2 * np.pi, n_bins + 1)
    participant_paths = []
    for _, group in frame.groupby("participant"):
        group = group.copy()
        group["phase_bin"] = pd.cut(group.target_phase, edges, labels=False, include_lowest=True, right=False)
        curve = group.groupby("phase_bin", observed=True)[["Gaze_x", "Gaze_y"]].median().reindex(range(n_bins))
        curve = curve.interpolate(limit_direction="both")
        participant_paths.append(curve.to_numpy())
    median_path = np.nanmedian(np.stack(participant_paths), axis=0)
    return median_path[:, 0], median_path[:, 1]


def gaze_metrics() -> pd.DataFrame:
    frame = pd.read_csv(NORMAL)
    return frame[frame.analysis_scope.eq("normal_task_excluding_GS")]


def plot_reference_heatmap(gaze: pd.DataFrame, metrics: pd.DataFrame) -> None:
    bounds = (-6.0, 6.0)
    edges = np.linspace(bounds[0], bounds[1], 91)
    centers = (edges[:-1] + edges[1:]) / 2
    densities = {c: equal_participant_density(gaze[gaze.condition.eq(c)], edges) for c in ORDER}
    positive = np.concatenate([d[d > 0] for d in densities.values()])
    vmax = float(np.quantile(positive, 0.995))
    levels = np.linspace(0, vmax, 10)
    theta = np.linspace(0, 2 * np.pi, 400)

    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.35), sharex=True, sharey=True)
    mappable = None
    for ax, condition in zip(axes.flat, ORDER):
        sub = gaze[gaze.condition.eq(condition)]
        density = densities[condition]
        ax.set_facecolor("#FFF9D9")
        mappable = ax.contourf(centers, centers, density.T, levels=levels, cmap="YlOrRd", alpha=0.78, extend="max")
        ax.contour(centers, centers, density.T, levels=levels[2:], colors="black", linewidths=0.55, alpha=0.85)

        # Equal numbers from each participant prevent a long record dominating the visible samples.
        sample_parts = []
        for _, group in sub.groupby("participant"):
            step = max(1, len(group) // 350)
            sample_parts.append(group.iloc[::step].head(350))
        sample = pd.concat(sample_parts)
        ax.scatter(sample.Gaze_x, sample.Gaze_y, s=1.4, color="#7BAA72", alpha=0.22, linewidths=0, label="Gaze samples")
        gx, gy = phase_trajectory(sub)
        ax.plot(gx, gy, color="#5A9A55", linewidth=0.8, alpha=0.95, label="Median gaze trajectory")
        ax.plot(4 * np.cos(theta), 4 * np.sin(theta), color="#3659D9", linewidth=1.15, label="Target trajectory")

        met = metrics[metrics.condition.eq(condition)]
        error = float(met.gaze_error_median.mean())
        fixation = float(met.normal_fixation_valid_time_pct.mean())
        core = float(met.gaze_within_0p50_valid_time_pct.mean())
        text = f"Gaze metrics:\nMedian relative error: {error:.2f}\nValid fixation: {fixation:.1f}%\nCore-range samples: {core:.1f}%"
        ax.text(
            0.03,
            0.04,
            text,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=5.8,
            bbox={"facecolor": "white", "edgecolor": "#555555", "linewidth": 0.55, "alpha": 0.88, "pad": 2.2},
        )
        ax.set_title(LABELS[condition], fontweight="bold", pad=3)
        ax.set_xlim(*bounds)
        ax.set_ylim(*bounds)
        ax.set_aspect("equal")
        ax.set_xticks([-6, -3, 0, 3, 6])
        ax.set_yticks([-6, -3, 0, 3, 6])
    axes[0, 0].legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#BBBBBB")
    for ax in axes[-1, :]:
        ax.set_xlabel("Horizontal task coordinate")
    for ax in axes[:, 0]:
        ax.set_ylabel("Vertical task coordinate")
    cbar = fig.colorbar(mappable, ax=axes, fraction=0.027, pad=0.025)
    cbar.set_label("Participant-balanced gaze density")
    fig.suptitle("Gaze distribution during the normal task", fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.085, right=0.90, bottom=0.075, top=0.935, hspace=0.19, wspace=0.12)
    save(fig, "preview_reference_style_gaze_distribution")


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def action_onsets(selected_runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = [
        "python_monotonic_time_s",
        "outer_decision_emitted",
        "outer_policy_selected_residual_target",
        "outer_base_B_residual_target",
        "experiment_event_code",
        "experiment_phase",
        "experiment_marker_visible",
    ]
    for rec in selected_runs[selected_runs.condition.eq("A")].itertuples(index=False):
        frame = pd.read_csv(path(str(rec.run_id), "decision"), usecols=lambda c: c in cols, low_memory=False)
        frame = frame[normal_mask(frame)]
        frame = frame[frame.outer_decision_emitted.astype("boolean").fillna(False)].copy()
        frame["delta"] = pd.to_numeric(frame.outer_policy_selected_residual_target, errors="coerce") - pd.to_numeric(frame.outer_base_B_residual_target, errors="coerce")
        changed = frame.delta <= -0.0249
        onset = changed & ~changed.shift(fill_value=False)
        last = -np.inf
        for idx in np.flatnonzero(onset.to_numpy()):
            t = float(frame.iloc[idx].python_monotonic_time_s)
            if t - last < 3.0:
                continue
            last = t
            rows.append({"participant": rec.participant, "run_id": rec.run_id, "onset_s": t})
    return pd.DataFrame(rows)


def collect_response(onsets: pd.DataFrame) -> pd.DataFrame:
    physical_cols = [
        "python_monotonic_time_s",
        "paper_sample_dt_s",
        "gaze_target_relative_error",
        "tracking_error_m",
        "interaction_motion_positive_impulse_increment_n_s",
        "robot_motion_positive_impulse_increment_n_s",
    ]
    decision_cols = [
        "python_monotonic_time_s",
        "outer_decision_emitted",
        "outer_policy_selected_residual_target",
        "outer_base_B_residual_target",
    ]
    edges = np.arange(-1.5, 3.0001, 0.1)
    all_rows = []
    for run_id, event_group in onsets.groupby("run_id"):
        p = pd.read_csv(path(str(run_id), "physical"), usecols=lambda c: c in physical_cols, low_memory=False)
        d = pd.read_csv(path(str(run_id), "decision"), usecols=lambda c: c in decision_cols, low_memory=False)
        d = d[d.outer_decision_emitted.astype("boolean").fillna(False)].copy()
        d["action_delta"] = pd.to_numeric(d.outer_policy_selected_residual_target, errors="coerce") - pd.to_numeric(d.outer_base_B_residual_target, errors="coerce")
        participant = str(event_group.participant.iloc[0])
        for event_number, onset in enumerate(event_group.onset_s, start=1):
            pf = p[(p.python_monotonic_time_s >= onset + edges[0]) & (p.python_monotonic_time_s < onset + edges[-1])].copy()
            df = d[(d.python_monotonic_time_s >= onset + edges[0]) & (d.python_monotonic_time_s < onset + edges[-1])].copy()
            pf["rel"] = pf.python_monotonic_time_s - onset
            df["rel"] = df.python_monotonic_time_s - onset
            pf["bin"] = pd.cut(pf.rel, edges, labels=False, include_lowest=True, right=False)
            df["bin"] = pd.cut(df.rel, edges, labels=False, include_lowest=True, right=False)
            base = pf[(pf.rel >= -1.0) & (pf.rel < 0)]
            base_dt = pd.to_numeric(base.paper_sample_dt_s, errors="coerce").fillna(0).clip(lower=0)
            base_duration = float(base_dt.sum())
            if base_duration <= 0:
                continue
            base_patient = float(pd.to_numeric(base.interaction_motion_positive_impulse_increment_n_s, errors="coerce").fillna(0).sum() / base_duration)
            base_robot = float(pd.to_numeric(base.robot_motion_positive_impulse_increment_n_s, errors="coerce").fillna(0).sum() / base_duration)
            for idx, group in pf.groupby("bin", observed=True):
                i = int(idx)
                dt = pd.to_numeric(group.paper_sample_dt_s, errors="coerce").fillna(0).clip(lower=0)
                duration = float(dt.sum())
                if duration <= 0:
                    continue
                action_group = df[df.bin.eq(i)]
                all_rows.append(
                    {
                        "participant": participant,
                        "run_id": run_id,
                        "event": event_number,
                        "time_s": float((edges[i] + edges[i + 1]) / 2),
                        "gaze_relative_error": float(pd.to_numeric(group.gaze_target_relative_error, errors="coerce").median()),
                        "action_delta": float(pd.to_numeric(action_group.action_delta, errors="coerce").median()) if not action_group.empty else np.nan,
                        "participant_force_change": float(pd.to_numeric(group.interaction_motion_positive_impulse_increment_n_s, errors="coerce").fillna(0).sum() / duration - base_patient),
                        "robot_force_change": float(pd.to_numeric(group.robot_motion_positive_impulse_increment_n_s, errors="coerce").fillna(0).sum() / duration - base_robot),
                        "tracking_error_mm": float(pd.to_numeric(group.tracking_error_m, errors="coerce").median() * 1000),
                    }
                )
    return pd.DataFrame(all_rows)


def participant_aggregate(response: pd.DataFrame) -> pd.DataFrame:
    event_mean = response.groupby(["participant", "run_id", "event", "time_s"], as_index=False).mean(numeric_only=True)
    return event_mean.groupby(["participant", "time_s"], as_index=False).mean(numeric_only=True)


def group_curve(per_participant: pd.DataFrame, value: str) -> pd.DataFrame:
    return (
        per_participant.groupby("time_s")[value]
        .agg(median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75), mean="mean")
        .reset_index()
    )


def plot_triggered_response(response: pd.DataFrame, onsets: pd.DataFrame) -> None:
    per = participant_aggregate(response)
    specs = [
        ("gaze_relative_error", "Relative gaze error", "#8A5A44"),
        ("action_delta", "Full action - same-history No-gaze action", "#D62728"),
        ("force", "Force change (N)", None),
        ("tracking_error_mm", "Tracking error (mm)", "#333333"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(6.85, 5.15), sharex=True)
    for ax, (value, ylabel, color) in zip(axes, specs):
        ax.axvspan(0, 3, color="#F0F0F0", zorder=-2)
        ax.axvline(0, color="black", linewidth=0.75, linestyle=(0, (3, 2)), zorder=-1)
        if value == "force":
            for metric, label, c, ls in [
                ("participant_force_change", "Participant contribution", "#D62728", "-"),
                ("robot_force_change", "Robot support", "#3572A5", "--"),
            ]:
                curve = group_curve(per, metric)
                ax.plot(curve.time_s, curve["median"], color=c, linestyle=ls, linewidth=1.35, label=label)
                ax.fill_between(curve.time_s, curve.q25, curve.q75, color=c, alpha=0.10, linewidth=0)
            ax.axhline(0, color="#777777", linewidth=0.65)
            ax.legend(frameon=False, ncol=2, loc="upper left")
        else:
            curve = group_curve(per, value)
            ax.plot(curve.time_s, curve["median"], color=color, linewidth=1.35)
            ax.fill_between(curve.time_s, curve.q25, curve.q75, color=color, alpha=0.12, linewidth=0)
            if value == "action_delta":
                ax.axhline(0, color="#777777", linewidth=0.65)
            if value == "tracking_error_mm":
                ax.axhline(20, color="#888888", linewidth=0.75, linestyle=(0, (2, 2)), label="20-mm task criterion")
                ax.legend(frameon=False, loc="upper left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(
        f"Normal-task gaze-triggered responses ({len(onsets)} events, {onsets.participant.nunique()} participants)",
        loc="left",
        fontweight="bold",
        pad=4,
    )
    axes[-1].set_xlabel("Time from the first executed gaze-dependent action (s)")
    axes[-1].set_xlim(-1.5, 3.0)
    fig.tight_layout(h_pad=0.45)
    save(fig, "preview_gaze_triggered_average_response")


def response_summary(response: pd.DataFrame, onsets: pd.DataFrame) -> dict:
    per = participant_aggregate(response)
    windows = [(0, 0.5, "0-0.5 s"), (0.5, 1, "0.5-1 s"), (1, 2, "1-2 s"), (2, 3, "2-3 s")]
    rows = []
    for start, end, label in windows:
        win = per[(per.time_s >= start) & (per.time_s < end)]
        by_patient = win.groupby("participant").mean(numeric_only=True)
        rows.append(
            {
                "window": label,
                "n_participants": len(by_patient),
                "participant_force_change_mean_n": float(by_patient.participant_force_change.mean()),
                "participant_force_positive_count": int((by_patient.participant_force_change > 0).sum()),
                "robot_force_change_mean_n": float(by_patient.robot_force_change.mean()),
                "robot_force_reduced_count": int((by_patient.robot_force_change < 0).sum()),
                "tracking_error_median_mm": float(by_patient.tracking_error_mm.median()),
                "within_20mm_count": int((by_patient.tracking_error_mm <= 20).sum()),
                "action_delta_mean": float(by_patient.action_delta.mean()),
            }
        )
    return {
        "event_count": int(len(onsets)),
        "participant_count": int(onsets.participant.nunique()),
        "participants": sorted(onsets.participant.unique().tolist()),
        "participant_first_aggregation": True,
        "windows": rows,
    }


def main() -> None:
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = selected()
    gaze = load_gaze(runs)
    metrics = gaze_metrics()
    plot_reference_heatmap(gaze, metrics)

    onsets = action_onsets(runs)
    response = collect_response(onsets)
    plot_triggered_response(response, onsets)
    response.to_csv(OUT / "gaze_triggered_event_binned_rows.csv", index=False)
    summary = response_summary(response, onsets)
    (OUT / "gaze_triggered_response_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {
        "status": "preview_only_not_manuscript_synced",
        "gaze_distribution_scope": "normal task excluding G/S and marker-visible rows",
        "density_weighting": "each participant contributes one normalized density before group averaging",
        "response_alignment": "first executed Full action differing from the recorded same-history No-gaze baseline by at least one action-grid step",
        "response_independent_unit": "participant; events averaged within participant first",
        "response_event_count": int(len(onsets)),
        "response_participant_count": int(onsets.participant.nunique()),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
