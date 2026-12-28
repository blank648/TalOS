"""Render the six preregistered E4-SIM figures from publication data."""

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.odom.dataset import K_VALUES
from ml.odom.evaluation import LABEL


FIGURES = {
    "calibration_curve": "Calibration size and Validation RMSE",
    "steady_transient": "Steady, transient and stationary motion",
    "drift_10s": "Ten-second endpoint drift",
    "ood_transfer": "ID and OOD transfer",
    "reference_rejection": "LiDAR reference coverage and rejection",
    "latency": "ROS 2 integration latency",
}
MODELS = ("nominal", "ridge_k20", "mlp_k20")
LEGEND = ("Nominal", "Ridge", "MLP")
NAMES = {"calibration": "Calibration", "validation": "Validation", "id_test": "ID test", "ood_test": "OOD test"}
TESTS = ("id_test", "ood_test")
COLORS = ("#6b7280", "#15658a", "#b65025")
INK = "#182734"


def _figure(title, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(7.8, 3.75), layout="constrained", squeeze=False)
    fig.suptitle(f"{title}\n{LABEL}", color=INK, fontsize=12, fontweight="bold")
    for ax in axes[0]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, color="#a6b0b8")
        ax.set_axisbelow(True)
    return fig, axes[0]


def _bars(ax, labels, values, names=LEGEND, colors=COLORS):
    x = np.arange(len(labels))
    step = 0.78 / len(values)
    for i, (name, value, color) in enumerate(zip(names, values, colors, strict=True)):
        ax.bar(x + (i - (len(values) - 1) / 2) * step, value, width=step * 0.88, label=name, color=color)
    ax.set_xticks(x, labels)


def _calibration(sim, _):
    fig, (ax,) = _figure(FIGURES["calibration_curve"])
    values = sim["selection"]["decision"]["per_k"]
    for i, (model, name, color) in enumerate(zip(("nominal", "ridge", "mlp"), LEGEND, COLORS, strict=True)):
        scores = [values[str(k)]["mean_trajectory_rmse_m_s"][f"{model}_k{k}" if i else model] for k in K_VALUES]
        ax.plot(K_VALUES, scores, marker=("o", "s", "^")[i], color=color, label=name, lw=2,
                linestyle="--" if i == 0 else "-")
    ax.set(xticks=K_VALUES, xlabel="Number of calibration trajectories (K)",
           ylabel="Mean trajectory RMSE (m/s)")
    ax.legend(frameon=False, loc="upper right")
    return fig


def _steady(sim, _):
    fig, axes = _figure(FIGURES["steady_transient"], 2)
    for ax, split in zip(axes, TESTS, strict=True):
        data = sim["splits"][split]["summary"]
        _bars(ax, ["Steady", "Transient", "Stationary"],
              [[data[model]["rmse_m_s"][kind] for kind in ("steady", "transient", "stationary")] for model in MODELS])
        ax.set_title(NAMES[split])
    axes[0].set_ylabel("Mean trajectory RMSE (m/s)")
    axes[1].legend(frameon=False)
    return fig


def _drift(sim, _):
    fig, axes = _figure(FIGURES["drift_10s"], 2)
    for ax, split in zip(axes, TESTS, strict=True):
        data = sim["splits"][split]["summary"]
        for i, model in enumerate(MODELS):
            drift = data[model]["drift"]
            ax.plot([drift["median_m"], drift["p95_m"]], [i, i], color=COLORS[i], lw=2.2)
            ax.scatter(drift["median_m"], i, color=COLORS[i], marker="o", zorder=3)
            ax.scatter(drift["mean_m"], i, color=COLORS[i], marker="D", zorder=3)
            ax.scatter(drift["p95_m"], i, color=COLORS[i], marker="|", s=95, zorder=3)
        count = data["nominal"]["drift"]["count"]
        ax.set(title=f"{NAMES[split]} · {count} eligible windows", xlabel="Endpoint displacement error (m)",
               yticks=range(3), yticklabels=LEGEND, ylim=(2.65, -0.65), xlim=(0, None))
    axes[0].set_title(axes[0].get_title() + "\nCircle median · diamond mean · tick p95", fontsize=9)
    axes[1].set_title(axes[1].get_title() + "\n ", fontsize=9)
    return fig


def _transfer(sim, _):
    fig, axes = _figure(FIGURES["ood_transfer"], 2)
    _bars(axes[0], [NAMES[split] for split in TESTS],
          [[sim["splits"][split]["summary"][model]["rmse_m_s"]["total"] for split in TESTS] for model in MODELS])
    axes[0].set(title="At K = 20", ylabel="Mean trajectory RMSE (m/s)")
    axes[0].legend(frameon=False)
    contrasts = sim["contrasts"]["by_split"]
    for split, color, offset in zip(TESTS, COLORS[1:], (-0.08, 0.08), strict=True):
        rows = [contrasts[split][f"mlp_k{k} - ridge_k{k}"] for k in K_VALUES]
        y = np.arange(len(rows)) + offset
        for row, position in zip(rows, y, strict=True):
            axes[1].plot(row["ci95_m_s"], [position, position], color=color)
        axes[1].scatter([row["difference_m_s"] for row in rows], y, color=color, label=NAMES[split], zorder=3)
    axes[1].axvline(0, color=INK, alpha=0.7, lw=1, linestyle="--")
    axes[1].set(title="Paired differences and 95% CIs", yticks=range(len(K_VALUES)),
                yticklabels=[f"K = {k}" for k in K_VALUES], xlabel="MLP minus Ridge RMSE (m/s)")
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(0, 0.26))
    return fig


def _reference(sim, _):
    fig, axes = _figure(FIGURES["reference_rejection"], 2)
    rows = sim["coverage"]["by_split"]
    splits = ("calibration", "validation", *TESTS)
    labels = [NAMES[split] for split in splits]
    axes[0].bar(labels, [rows[split]["accepted"] / rows[split]["scheduled"] * 100 for split in splits], color=COLORS[1])
    axes[0].set(ylabel="Accepted scheduled intervals (%)", ylim=(0, 100))
    fields = ("missing_scan", "low_score")
    _bars(axes[1], labels, [[rows[split]["reasons"][key] for split in splits] for key in fields],
          ("Missing endpoint", "Low score"), COLORS[1:])
    axes[1].set_ylabel("Intervals flagged")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=19)
    return fig


def _latency(_, ros):
    fig, (ax,) = _figure(FIGURES["latency"])
    data = ros["timing"]["modes"]
    _bars(ax, LEGEND, [[data[mode][field] / 1e6 for mode in ("nominal", "ridge", "mlp")]
                       for field in ("median_ns", "p95_ns", "p99_ns", "max_ns")],
          ("Median", "p95", "p99", "Maximum"), ("#93a2af", *COLORS))
    ax.set_yscale("log")
    ax.axhline(1, color=INK, lw=1, ls="--", label="1 ms p99 threshold")
    ax.set(ylabel="Elapsed time per tick (ms, log scale)", ylim=(5e-5, 2))
    ax.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93), fontsize=8)
    return fig


def render_figures(directory, simulation, ros):
    """Write PNG and PDF exports with fixed metadata and bundled fonts."""
    plotters = (_calibration, _steady, _drift, _transfer, _reference, _latency)
    settings = {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "text.color": INK,
                "axes.labelcolor": INK, "axes.edgecolor": "#65778a", "axes.titlecolor": INK,
                "figure.facecolor": "white", "axes.facecolor": "white"}
    with mpl.rc_context(settings):
        for (name, title), plot in zip(FIGURES.items(), plotters, strict=True):
            fig = plot(simulation, ros)
            try:
                fig.savefig(directory / f"{name}.png", dpi=180, metadata={"Title": title, "Description": LABEL})
                fig.savefig(directory / f"{name}.pdf", metadata={
                    "Title": title, "Subject": LABEL, "CreationDate": None,
                })
            finally:
                plt.close(fig)
