"""Plot the E1 success curves from the completed summary.json."""

import json
import os
from pathlib import Path


THESIS = Path(__file__).resolve().parents[2]
RESULTS = THESIS / "results/e1_baseline"
PANELS = (("2", "N = 2"), ("5", "N = 5"), ("overall", "Agregat N ∈ {2, 5}"))
STYLES = (
    ("Uniform", "#0072B2", "-", "o", 7, "none"),
    ("Curriculum", "#B44800", "--", "s", 5, "none"),
    ("Anti", "#76529B", ":", "^", 3.5, "#76529B"),
)


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    if "MPLCONFIGDIR" not in os.environ:
        cache = THESIS / "runs/e1_baseline/matplotlib"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache)

    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    phase1_end = summary["runs"][0]["phase1_end_update"]
    curves = summary["summary_by_regime"]
    updates = sorted(map(int, curves["Uniform"]))
    with rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42}):
        fig = Figure(figsize=(12, 4.3))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 3, sharex=True, sharey=True)
        for ax, (group, title) in zip(axes, PANELS):
            expert = summary["expert"]
            reference = expert["overall"] if group == "overall" else expert["by_n"][group]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE5EC", linewidth=0.7)
            # Distinct, nested markers keep coincident success curves visible.
            for regime, color, linestyle, marker, markersize, markerfacecolor in STYLES:
                stats = [curves[regime][str(u)][group] for u in updates]
                ax.fill_between(updates, [row["min"] for row in stats],
                                [row["max"] for row in stats], color=color, alpha=0.15, lw=0)
                ax.plot(updates, [row["mean"] for row in stats], color=color, ls=linestyle,
                        marker=marker, ms=markersize, mfc=markerfacecolor, lw=1.4, label=regime, zorder=4)
            ax.axhline(reference["success"], color="#232D39", ls="--", lw=1.2, label="Expert")
            ax.axvline(phase1_end, color="#586673", ls=":", lw=1.4,
                       label=f"Sfârșit Faza 1 (u = {phase1_end})")
            ax.set_title(title, loc="left", fontweight="bold", pad=9)
            ax.set_ylim(-0.04, 1.05)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks([updates[0], phase1_end, 2297, updates[-1]])
            ax.tick_params(length=3, pad=5)
        axes[0].set_ylabel("Succes în rollout")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.subplots_adjust(left=0.08, right=0.985, bottom=0.25, top=0.76, wspace=0.16)
        fig.suptitle("E1-baseline · Succes în funcție de actualizări", y=0.97,
                     fontsize=16, fontweight="bold")
        fig.text(0.5, 0.865, "Medie și interval [min, max] pe 3 semințe", ha="center", color="#425160")
        fig.supxlabel("Actualizări", y=0.125)
        fig.legend(handles, labels, loc="lower center", ncols=5, frameon=False, bbox_to_anchor=(0.5, 0.01))
        fig.savefig(RESULTS / "success_vs_updates.png", dpi=300)
        fig.savefig(RESULTS / "success_vs_updates.pdf")


if __name__ == "__main__":
    main()
