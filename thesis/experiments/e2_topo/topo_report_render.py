"""Render the CCR-07 scientific report and linked publication figures."""

from itertools import product
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
import numpy as np

from ml.eval.topo_rollout import PASSTHROUGH, SHIELDED
from tools.dod import CCR07A_BUDGET_DISCLOSURE, CCR07_LIMITATION, CCR07_REGIMES, CCR07_VERDICTS

TOPOLOGIES = {"topo_3way": "3-way", "4-way": "4-way", "topo_5way": "5-way"}
MODE_LABELS = {PASSTHROUGH: "Passthrough", SHIELDED: "Aegis Z1 Follow"}
REGIME_COLORS = ("#146c86", "#b46525", "#6e568f")
REGIME_HATCHES = ("", "//", "...")
SUCCESS_FIGURE = "physical_success_by_topology"
CONTRAST_FIGURE = "paired_ood_contrasts"


def _success_figure(summary: dict) -> Figure:
    rows = {(row["topology"], row["n_agents"], row["mode"], row["regime"]): row["physical_success"]
            for row in summary["ood_pooled"] + summary["four_way"]}
    figure = Figure(figsize=(8.5, 6), layout="constrained")
    axes = figure.subplots(2, 2, sharex=True, sharey=True)
    figure.suptitle("Physical success across junction topologies", fontsize=15, fontweight="bold")
    positions = np.arange(len(TOPOLOGIES))
    for (mode, n), ax in zip(product(MODE_LABELS, (2, 5)), axes.flat, strict=True):
        ax.set(title=f"{MODE_LABELS[mode]} · N = {n}", ylim=(0, 105))
        ax.set_xticks(positions, TOPOLOGIES.values())
        ax.yaxis.set_major_locator(MultipleLocator(25))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for offset, (regime, color, hatch) in enumerate(zip(CCR07_REGIMES, REGIME_COLORS, REGIME_HATCHES, strict=True)):
            rates = [rows[topology, n, mode, regime] for topology in TOPOLOGIES]
            available = [i for i, value in enumerate(rates) if isinstance(value, (int, float))]
            ax.bar(positions[available] + (offset - 1) * 0.23, [100 * rates[i] for i in available],
                   width=0.21, color=color, hatch=hatch, edgecolor="#25303a", linewidth=0.5, label=regime)
        if (n, mode) == (2, SHIELDED):
            ax.text(1, 45, "N/A\nNo frozen\nreference", ha="center", va="center", fontsize=9, color="#414954")
    axes[0, 0].set_ylabel("Physical success (%)")
    axes[1, 0].set_ylabel("Physical success (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    return figure


def _contrast_figure(summary: dict) -> Figure:
    figure = Figure(figsize=(9.5, 4.7), layout="constrained")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)
    figure.suptitle("Paired effects on out-of-distribution physical success", fontsize=15, fontweight="bold")
    for comparison, ax in zip(("Uniform", "Anti"), axes, strict=True):
        rows = [row for row in summary["contrasts"] if row["comparison"] == comparison]
        labels = [f"{TOPOLOGIES[row['topology']]} · N = {row['n_agents']} · {MODE_LABELS[row['mode']]}"
                  for row in rows]
        for i, row in enumerate(rows):
            lo, hi = row["ci95_pp"]
            mean = row["mean_pp"]
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o", markersize=4, capsize=3,
                        color=REGIME_COLORS[0], label="Mean and 95% interval" if i == 0 else None)
        ax.axvline(0, color="#69727c", linestyle="--", linewidth=1)
        ax.set(title=f"Curriculum − {comparison}", xlabel="Difference (percentage points)")
        ax.set_yticks(range(len(labels)), labels)
        ax.grid(axis="x", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", frameon=False)
    return figure


def _rate(value: float) -> str:
    return f"{value:.2%}"


def _row(values) -> str:
    return "| " + " | ".join(map(str, values)) + " |"


def _outcomes(rows: list[dict]) -> str:
    lines = [
        "| Topology | N | Regime | Episodes | Physical success | Admissibility violation | Success and admissible | "
        "Deadlock | Timeout | Wall | Robot–robot | Simultaneous |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        identity = TOPOLOGIES[row["topology"]], row["n_agents"], row["regime"]
        if isinstance(row["physical_success"], str):
            lines.append(_row((*identity, "—", row["physical_success"], *(["—"] * 7))))
            continue
        outcome = [row[key] for key in ("physical_success", "admissibility_violation", "success_and_admissible",
                                        "deadlock", "timeout")]
        contacts = [row["first_contact"][key] for key in ("wall", "robot_robot", "simultaneous")]
        lines.append(_row((*identity, row["episodes"], *map(_rate, outcome + contacts))))
    return "\n".join(lines)


def _timing(rows: list[dict]) -> str:
    lines = [
        "| Topology | N | Regime | Veto tick rate | Veto episode rate | Eligible pairs | Mean time ratio |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        identity = TOPOLOGIES[row["topology"]], row["n_agents"], row["regime"]
        if isinstance(row["physical_success"], str):
            lines.append(_row((*identity, "—", "—", "—", "—")))
            continue
        ratio = row["normalized_time"]
        lines.append(_row((*identity, _rate(row["veto_tick_rate"]), _rate(row["veto_episode_rate"]),
                           row["eligible_pairs"], "N/A" if ratio is None else f"{ratio:.3f}")))
    return "\n".join(lines)


def _retraining_table(summary: dict) -> str:
    lines = [
        "| Topology | Physical successes | Success rate | Gap to frozen 4-way (pp) | "
        "Wall or simultaneous | Robot–robot or simultaneous |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for topology, row in summary["retraining_counts"].items():
        episodes = row["episodes"]
        successes = row["physical_success"]
        lines.append(_row((TOPOLOGIES[topology], f"{successes}/{episodes}", _rate(successes / episodes),
                           f"{100 * (0.992 - successes / episodes):.2f}",
                           f"{row['wall_or_simultaneous']}/{episodes}",
                           f"{row['robot_robot_or_simultaneous']}/{episodes}")))
    return "\n".join(lines)


def _admission_table(summary: dict) -> str:
    lines = [
        "| Sample | Topology | N | Deadline (s) | Admitted | Rejected | Rejection rate | Physical success |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cells in summary["expert_admission"].items():
        label = "Independent E0 gate" if name == "independent_e0" else "Frozen E2 benchmark"
        for cell in cells:
            lines.append(_row((label, TOPOLOGIES[cell["topology"]], cell["n_agents"], cell["primary_deadline_s"],
                               cell["n_admitted"], cell["n_rejected"], _rate(cell["rejection_rate"]),
                               _rate(cell["physical_success"]))))
    return "\n".join(lines)


def _contrasts_table(summary: dict) -> str:
    lines = [
        "| Topology | N | Mode | Contrast | Paired differences (seeds 0–4) | Mean (pp) | 95% CI (pp) | Interpretation |",
        "|---|---:|---|---|---|---:|---|---|",
    ]
    for row in summary["contrasts"]:
        lo, hi = row["ci95_pp"]
        deltas = ", ".join(f"{delta:+.0f}" for delta in row["by_seed_pp"])
        lines.append(_row((TOPOLOGIES[row["topology"]], row["n_agents"], MODE_LABELS[row["mode"]],
                           f"Curriculum − {row['comparison']}", deltas, f"{row['mean_pp']:+.1f}",
                           f"[{lo:+.1f}, {hi:+.1f}]", row["verdict"])))
    return "\n".join(lines)


def _report(summary: dict) -> str:
    rationale = (
        "The binding rule recommends multi-topology re-training in the order **3-way → 4-way → 5-way**."
        if summary["verdict"] == CCR07_VERDICTS[1]
        else "Both out-of-distribution topologies meet all four preregistered thresholds."
    )
    sections = [
        "# E2-topo zero-shot topology generalization",
        "**Thesis coordinator** Prof. dr. Radu Tudor Ionescu",
        f"## Binding verdict\n\n**{summary['verdict']}**\n\n{rationale}",
        f"Methodological audit **{summary['methodological_status']}**. The rule uses exact episode counts for "
        "Curriculum with five agents in Aegis Z1 Follow, pooling the five training seeds within each topology. "
        "Each topology requires at least 200 successes and a gap of at most 10 percentage points from the frozen "
        "4-way success rate of 99.2%, which raises the effective threshold to 223 successes out of 250. "
        "Each first-contact category in the table has a cap of 5 out of 250. Simultaneous contacts count toward "
        "both caps.",
        _retraining_table(summary),
        "## Protocol and scope",
        "Fifteen frozen E1-v2 checkpoints at update 3603 cover Curriculum, Uniform, and Anti with five training "
        "seeds per regime. Evaluation used frozen D2 normalization, observation mask `[3]` after z-scoring, "
        "evaluation mode, zero training updates, and zero DART noise. Within each topology and fleet size, "
        "all policies and both modes used the same ordered set of 50 expert-admitted scenarios. There were "
        "6,000 policy episodes and 200 benchmark expert episodes.",
        "The 4-way passthrough values come from the frozen E1-v2 rollout evaluation at update 3603. The Aegis Z1 "
        "Follow values come from the frozen C3 shield rollout evaluation at the same update. The 4-way comparison "
        "is descriptive across topologies. All 4-way results come from the frozen records with zero reruns. "
        "**4-way, N=2, aegis_z1_follow** is **N/A — no frozen reference**.",
        CCR07A_BUDGET_DISCLOSURE,
        "### Expert feasibility and admission",
        "All four independent E0 cells passed the amended feasibility gate at their primary deadlines. "
        "For 5-way with five agents, **109 of 309 attempts (35.28%)** were rejected by independent E0 admission. "
        "The frozen E2 policy benchmark rejected 31 of 81 attempts (38.27%) in that cell. Admission conditions the "
        "results on feasible scenarios and may favor scenarios compatible with the 6 m communication range, "
        "three held V2V slots, and landmark visibility constraints. These results characterize the admitted "
        "scenario population.",
        _admission_table(summary),
        "## Physical outcomes, intervention, and completion time",
        "Physical success requires all agents to finish by the primary deadline without collision. Rates use "
        "the full 50-episode lot per training seed and 250 episodes per pooled policy cell. First-contact rates "
        "classify the first collision tick as wall, robot–robot, or simultaneous. Veto tick rate divides vetoes "
        "by active agent ticks, and veto episode rate counts episodes with at least one veto. Passthrough has "
        "zero vetoes. The time ratio averages policy completion time divided by paired expert completion time "
        "over the eligible pairs in which both physically succeed. The ratio is unavailable when there are "
        "zero eligible pairs.",
        f"![Physical success by topology and evaluation mode]({SUCCESS_FIGURE}.png)\n\n"
        f"**Figure 1.** Pooled physical success by topology, fleet size, mode, and training regime. Each bar "
        f"represents 250 episodes under the corresponding deadline. [PNG]({SUCCESS_FIGURE}.png) "
        f"· [PDF]({SUCCESS_FIGURE}.pdf)",
    ]
    for mode, label in MODE_LABELS.items():
        rows = sorted(
            (row for row in summary["ood_pooled"] + summary["four_way"] if row["mode"] == mode),
            key=lambda row: (row["n_agents"], TOPOLOGIES[row["topology"]], CCR07_REGIMES.index(row["regime"])),
        )
        sections.extend([f"### {label}", _outcomes(rows), _timing(rows)])
    sections.extend([
        "## Paired out-of-distribution contrasts",
        "Each contrast uses Curriculum minus the indicated regime on physical success. The five differences "
        "and estimates are in percentage points. The 95% percentile intervals use 10,000 resamples with "
        "`default_rng(0)` and linear percentiles. An interval wholly above zero indicates Curriculum advantage, "
        "and an interval wholly below zero indicates Curriculum disadvantage. Intervals that include zero are inconclusive.",
        f"> {CCR07_LIMITATION}",
        f"![Paired physical success contrasts by topology, fleet size, and mode]({CONTRAST_FIGURE}.png)\n\n"
        f"**Figure 2.** Paired means and 95% intervals. The dashed line marks zero difference. "
        f"[PNG]({CONTRAST_FIGURE}.png) · [PDF]({CONTRAST_FIGURE}.pdf)",
        _contrasts_table(summary),
        "## Provenance",
        f"Evaluation execution commit `{summary['provenance']['execution_commit']}`. The [machine-readable "
        "summary](summary.json) preserves the complete evaluation records and provenance and provides the frozen "
        "4-way reference digests. The [independent feasibility summary](../e0_topo/summary.json) and "
        "[ordered scenario benchmark](../e0_topo/benchmark.json) record the admission attempts.",
    ])
    return "\n\n".join(sections) + "\n"


def write_publication(output: Path, summary: dict) -> None:
    """Write the report, JSON summary, and matching 300 dpi PNG and vector PDF figures."""
    for stem, figure in ((SUCCESS_FIGURE, _success_figure(summary)), (CONTRAST_FIGURE, _contrast_figure(summary))):
        figure.savefig(output / f"{stem}.png", dpi=300)
        figure.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None})
    (output / "report.md").write_text(_report(summary), encoding="utf-8")
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
