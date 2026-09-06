"""Create paper-scale previews for the N=8 result-figure extensions.

The outputs are previews only and do not replace the current formal figure.
Preview 1 adds paired 95% confidence intervals and favorable-direction counts
to the three Rule-referenced mean bars. Preview 2 shows the controller-level
tracking/contribution/support trade-off using absolute physical quantities.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(r"D:/RL")
PROJECT = ROOT / "v10_independent"
WHOLE_DATA = PROJECT / "reports/V10_FORMAL_P01_P08_N8_WHOLE_SESSION_0828.csv"
NORMAL_DATA = PROJECT / "reports/V10_FORMAL_N8_NORMAL_TASK_METRICS_0828.csv"
OUT = ROOT / "figures/formal_n8_result_extension_previews_0830"

CONDITIONS = ["A", "B", "D"]
ALL_CONDITIONS = ["A", "B", "C", "D"]
LABELS = {"A": "Full", "B": "No-gaze", "C": "Rule", "D": "Fixed"}
BAR_LABELS = {"A": "Full", "B": "No-\ngaze", "D": "Fixed"}
COLORS = {"A": "#D62728", "B": "#5B8DB8", "C": "#777777", "D": "#E0A458"}


def paired_effects(frame: pd.DataFrame, metric: str, direction: str) -> pd.DataFrame:
    pivot = frame.pivot(index="participant", columns="condition", values=metric)
    rows = []
    for condition in CONDITIONS:
        if direction == "higher":
            effect = pivot[condition] - pivot["C"]
        elif direction == "lower":
            effect = pivot["C"] - pivot[condition]
        else:
            raise ValueError(direction)
        half = t.ppf(0.975, len(effect) - 1) * effect.std(ddof=1) / np.sqrt(len(effect))
        rows.append(
            {
                "condition": condition,
                "mean": effect.mean(),
                "ci_low": effect.mean() - half,
                "ci_high": effect.mean() + half,
                "favorable": int((effect > 0).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("condition")


def within_subject_ci(frame: pd.DataFrame, metric: str) -> tuple[pd.Series, pd.Series]:
    pivot = frame.pivot(index="participant", columns="condition", values=metric)[ALL_CONDITIONS]
    means = pivot.mean(axis=0)
    normalized = pivot.sub(pivot.mean(axis=1), axis=0).add(pivot.to_numpy().mean())
    morey = np.sqrt(len(ALL_CONDITIONS) / (len(ALL_CONDITIONS) - 1))
    half = (
        normalized.std(axis=0, ddof=1)
        / np.sqrt(len(normalized))
        * t.ppf(0.975, len(normalized) - 1)
        * morey
    )
    return means, half


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def preview_statistical_strength(whole: pd.DataFrame, normal: pd.DataFrame) -> None:
    panels = [
        ("(a) Tracking", whole, "E50_mm", "lower", "E50 reduction (mm)"),
        ("(b) Contribution", whole, "participant_impulse_n_s", "higher", "Impulse gain (N·s)"),
        (
            "(c) Visual attention",
            normal,
            "normal_fixation_valid_time_pct",
            "higher",
            "Fixation gain (pp)",
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.78), constrained_layout=False)
    for ax, (title, frame, metric, direction, ylabel) in zip(axes, panels):
        effects = paired_effects(frame, metric, direction)
        means = effects.loc[CONDITIONS, "mean"].to_numpy()
        low = effects.loc[CONDITIONS, "ci_low"].to_numpy()
        high = effects.loc[CONDITIONS, "ci_high"].to_numpy()
        yerr = np.vstack([means - low, high - means])
        x = np.arange(3)
        ax.bar(
            x,
            means,
            width=0.56,
            color=[COLORS[c] for c in CONDITIONS],
            edgecolor="#263238",
            linewidth=0.35,
            zorder=3,
        )
        ax.errorbar(
            x,
            means,
            yerr=yerr,
            fmt="none",
            ecolor="#111111",
            elinewidth=0.65,
            capsize=2.0,
            capthick=0.65,
            zorder=5,
        )
        ax.axhline(0, color="#263238", linewidth=0.65, zorder=4)
        ax.set_xticks(x, [BAR_LABELS[c] for c in CONDITIONS])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", pad=4)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.3, alpha=0.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", length=1.8, width=0.45, pad=1.5)
        span = max(high.max(), 0) - min(low.min(), 0)
        margin = max(span * 0.10, 1e-6)
        ax.set_ylim(min(low.min(), 0) - margin * 1.25, max(high.max(), 0) + margin * 1.45)
        for pos, condition in enumerate(CONDITIONS):
            row = effects.loc[condition]
            ax.text(
                pos,
                ax.get_ylim()[0] + 0.025 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                f"{int(row['favorable'])}/8",
                ha="center",
                va="bottom",
                fontsize=5.3,
                color="#455A64",
            )
            offset = 0.035 * (ax.get_ylim()[1] - ax.get_ylim()[0])
            ax.text(
                pos,
                row["mean"] + (offset if row["mean"] >= 0 else -offset),
                f"{row['mean']:+.2f}",
                ha="center",
                va="bottom" if row["mean"] >= 0 else "top",
                fontsize=5.7,
                fontweight="bold" if condition == "A" else "normal",
            )
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.24, top=0.86, wspace=0.63)
    fig.text(
        0.5,
        0.018,
        "Rule baseline = 0; labels inside panels show favorable participants (n/8)",
        ha="center",
        va="bottom",
        fontsize=5.2,
        color="#455A64",
    )
    stem = OUT / "preview_main_bars_with_ci_and_direction_counts"
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def preview_tradeoff(whole: pd.DataFrame) -> None:
    metrics = {
        metric: within_subject_ci(whole, metric)
        for metric in ["E50_mm", "participant_impulse_n_s", "robot_support_impulse_n_s"]
    }
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.72), constrained_layout=False)
    panels = [
        (
            axes[0],
            "(a) Performance–contribution",
            "E50_mm",
            "Median tracking error (mm)",
        ),
        (
            axes[1],
            "(b) Contribution–support allocation",
            "robot_support_impulse_n_s",
            "Robot-support impulse (N·s)",
        ),
    ]
    y_means, y_half = metrics["participant_impulse_n_s"]
    for ax, title, x_metric, xlabel in panels:
        x_means, x_half = metrics[x_metric]
        for condition in ALL_CONDITIONS:
            ax.errorbar(
                x_means[condition],
                y_means[condition],
                xerr=x_half[condition],
                yerr=y_half[condition],
                fmt="o",
                ms=5.2 if condition == "A" else 4.5,
                mfc=COLORS[condition],
                mec="#263238",
                mew=0.45,
                ecolor=COLORS[condition],
                elinewidth=0.65,
                capsize=2.0,
                alpha=0.95,
                zorder=4 if condition == "A" else 3,
            )
            if x_metric == "E50_mm":
                offsets = {
                    "A": (4, -12),
                    "B": (4, 6),
                    "C": (4, -13),
                    "D": (4, 6),
                }
            else:
                offsets = {
                    "A": (5, -13),
                    "B": (5, 7),
                    "C": (5, -13),
                    "D": (-28, 7),
                }
            dx, dy = offsets[condition]
            ax.annotate(
                LABELS[condition],
                (x_means[condition], y_means[condition]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=5.8,
                fontweight="bold" if condition == "A" else "normal",
                color="#172126",
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Participant impulse (N·s)")
        ax.set_title(title, fontweight="bold", pad=4)
        ax.grid(color="#D9D9D9", linewidth=0.3, alpha=0.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", length=1.8, width=0.45, pad=1.5)
    axes[0].invert_xaxis()
    axes[0].text(
        0.03,
        0.97,
        "better task state  ←    ↑ greater contribution",
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=5.1,
        color="#455A64",
    )
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.24, top=0.84, wspace=0.52)
    fig.text(
        0.5,
        0.025,
        "Points are controller means; error bars are repeated-measures 95% CIs (N = 8)",
        ha="center",
        va="bottom",
        fontsize=5.2,
        color="#455A64",
    )
    stem = OUT / "preview_controller_tradeoff"
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    whole = pd.read_csv(WHOLE_DATA)
    normal = pd.read_csv(NORMAL_DATA)
    normal = normal.loc[normal["analysis_scope"].eq("normal_task_excluding_GS")]
    assert len(whole) == 32 and len(normal) == 32
    preview_statistical_strength(whole, normal)
    preview_tradeoff(whole)
    print(OUT)


if __name__ == "__main__":
    main()
