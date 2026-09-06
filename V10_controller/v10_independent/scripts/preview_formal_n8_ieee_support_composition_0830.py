"""Preview an IEEE-column support-composition figure for the formal N=8 data.

The visual structure follows Matplotlib's official stacked-bar example and
uses the public SciencePlots ``science`` + ``ieee`` styles.  This is a preview
only; it does not replace a manuscript figure.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import scienceplots  # noqa: F401


ROOT = Path(r"D:/RL")
DATA = ROOT / "v10_independent/reports/V10_FORMAL_P01_P08_N8_WHOLE_SESSION_0828.csv"
OUT = ROOT / "figures/formal_n8_result_extension_previews_0830"

ORDER = ["A", "B", "C", "D"]
LABELS = {"A": "Full", "B": "No-gaze", "C": "Rule", "D": "Fixed"}


def main() -> None:
    frame = pd.read_csv(DATA)
    means = frame.groupby("condition").mean(numeric_only=True)
    participant = [means.loc[c, "participant_impulse_n_s"] for c in ORDER]
    robot = [means.loc[c, "robot_support_impulse_n_s"] for c in ORDER]

    OUT.mkdir(parents=True, exist_ok=True)
    with plt.style.context(["science", "ieee", "no-latex"]):
        fig, ax = plt.subplots(figsize=(3.35, 2.15))
        x = range(len(ORDER))
        bars_p = ax.bar(
            x,
            participant,
            width=0.58,
            label="Participant contribution",
            color="#D95F5F",
            edgecolor="black",
            linewidth=0.55,
        )
        ax.bar(
            x,
            robot,
            width=0.58,
            bottom=participant,
            label="Robot support",
            color="#79A9D1",
            edgecolor="black",
            linewidth=0.55,
            hatch="///",
        )

        # A is the proposed complete controller; the outline provides emphasis
        # without changing the component color semantics.
        for patch in (bars_p[0], ax.patches[len(ORDER)]):
            patch.set_linewidth(1.15)

        ax.set_xticks(list(x), [LABELS[c] for c in ORDER])
        ax.set_ylabel("Task-direction impulse (N·s)")
        ax.set_ylim(0, 745)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
        ax.grid(axis="y", color="#D8D8D8", linewidth=0.35)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.subplots_adjust(left=0.17, right=0.985, bottom=0.18, top=0.84)

        stem = OUT / "preview_ieee_support_composition"
        fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
        fig.savefig(stem.with_suffix(".svg"), facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
