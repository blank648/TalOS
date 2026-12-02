"""Publish the E1-full figure and Romanian report from the completed summaries."""

import json
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from .plot import PANELS, STYLES


THESIS = Path(__file__).resolve().parents[2]
RESULTS = THESIS / "results/e1_full"
RUNS = THESIS / "runs/e1_full"
REGIMES = ("Curriculum", "Uniform", "Anti")
SECONDARY = ("collisions", "deadlock", "timeout")


def _group_metrics(row: dict, group: str) -> dict:
    return row["overall"] if group == "overall" else row["by_n"][group]


def plot(summary: dict, staging: Path) -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache = RUNS / "matplotlib"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache)

    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    phase1 = summary["runs"][0]["phase1_end_update"]
    curves = summary["summary_by_regime"]
    updates = sorted(map(int, curves["Uniform"]))
    with rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42}):
        fig = Figure(figsize=(12, 4.3))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 3, sharex=True, sharey=True)
        for ax, (group, title) in zip(axes, PANELS, strict=True):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE5EC", linewidth=0.7)
            for regime, color, linestyle, marker, size, facecolor in STYLES:
                stats = [curves[regime][str(u)][group] for u in updates]
                ax.fill_between(updates, [row["min"] for row in stats],
                                [row["max"] for row in stats], color=color, alpha=0.15, lw=0)
                ax.plot(updates, [row["mean"] for row in stats], color=color, ls=linestyle,
                        marker=marker, ms=size, mfc=facecolor, lw=1.4, label=regime, zorder=4)
            ax.axhline(_group_metrics(summary["expert"], group)["success"],
                       color="#232D39", ls="--", lw=1.2, label="Expert")
            ax.axvline(phase1, color="#586673", ls=":", lw=1.4,
                       label=f"Sfârșit Faza 1 (u = {phase1})")
            ax.set_title(title, loc="left", fontweight="bold", pad=9)
            ax.set_ylim(-0.04, 1.05)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks([updates[0], phase1, updates[len(updates) // 2 + 1], updates[-1]])
            ax.tick_params(length=3, pad=5)

        axes[0].set_ylabel("Succes în rollout")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.subplots_adjust(left=0.08, right=0.985, bottom=0.25, top=0.76, wspace=0.16)
        fig.suptitle("E1-full pe D1 · Succes în funcție de actualizări", y=0.97,
                     fontsize=16, fontweight="bold")
        fig.text(0.5, 0.865, "Medie și interval [min, max] pe 5 semințe", ha="center", color="#425160")
        fig.supxlabel("Actualizări", y=0.125)
        fig.legend(handles, labels, loc="lower center", ncols=5, frameon=False, bbox_to_anchor=(0.5, 0.01))
        fig.savefig(staging / "success_vs_updates.png", dpi=300)
        fig.savefig(staging / "success_vs_updates.pdf", metadata={"CreationDate": None, "ModDate": None})


def _number(value: float, precision: int = 2, *, signed: bool = False) -> str:
    number = round(value, precision) or 0.0
    sign = "+" if signed and number else ""
    return f"{number:{sign}.{precision}f}".replace(".", ",")


def _percent(value: float, precision: int = 1) -> str:
    return f"{_number(100 * value, precision)}%"


def _contrast(cell: dict) -> str:
    lower, upper = map(_number, cell["ci95"])
    return f"{_number(cell['mean_pp'], signed=True)} [{lower} … {upper}]"


def _interpret(cell: dict, ref: str) -> str:
    lower, upper = (round(value, 10) for value in cell["ci95"])
    if lower == upper == 0:
        return f"diferența față de {ref} este zero la toate cele cinci semințe"
    if lower > 0:
        return f"Curriculum are un avantaj față de {ref} (IC 95% deasupra lui zero)"
    if upper < 0:
        return f"Curriculum are succes mai mic decât {ref} (IC 95% sub zero)"
    return f"IC 95% față de {ref} include zero"


def report(summary: dict, heldout: dict) -> str:
    curves = summary["summary_by_regime"]
    contrasts = curves["paired_differences_pp"]
    phase1, endpoint = summary["runs"][0]["phase1_end_update"], summary["runs"][0]["U"]
    lines = [
        "# Poarta G-E1F — E1-full și generalizarea heldout_n10",
        "",
        "Coordonatorul licenței este Prof. dr. Radu Tudor Ionescu.",
        "",
        "Pe D1 cu masca vidă, am evaluat 15 politici (3 regimuri × 5 semințe) și expertul pe 100 de "
        "scenarii comune `rollout_eval` (50 la N = 2 și 50 la N = 5). Am reutilizat cele cinci rulări "
        "`Uniform` din CCR-04, inclusiv metricile de endpoint pentru E1, și am antrenat zece politici noi. "
        "Toate regimurile au parcurs aceeași mulțime de minibatch-uri și aceeași Fază 2 pe sămânță, "
        f"cu {endpoint} actualizări per politică. Am evaluat toate cele zece checkpoint-uri și "
        f"frontiera reconstituită în memorie la u = {phase1}, cu paritate verificată la 360, 719 și "
        "1079 actualizări. Am executat protocolul integral (BI = +22,0 h).",
        "",
        "## RQ1 — Efectul ordinii la buget egal",
        "",
        "Ratele sunt medii pe cinci semințe. Contrastele sunt diferențe pereche în puncte procentuale "
        "cu IC 95% bootstrap percentilă (10.000 de reeșantionări a câte cinci perechi, RNG 0), "
        "condiționate de lotul fix. Valorile individuale sunt în [rezultatele E1](summary.json).",
        "",
        "| u | Grup | Curriculum | Uniform | Anti | Expert | Curriculum − Uniform (pp, IC 95%) | "
        "Curriculum − Anti (pp, IC 95%) |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for update in (phase1, endpoint):
        u = str(update)
        for group, label in PANELS:
            means = [_percent(curves[regime][u][group]["mean"]) for regime in REGIMES]
            expert = _percent(_group_metrics(summary["expert"], group)["success"])
            differences = [_contrast(contrasts[u][f"Curriculum_minus_{ref}"][group])
                           for ref in ("Uniform", "Anti")]
            lines.append("| " + " | ".join([u, label, *means, expert, *differences]) + " |")
    lines.append("")
    for update, context in ((phase1, "La frontiera Fazei 1"), (endpoint, "La endpoint")):
        first, second = (_interpret(contrasts[str(update)][f"Curriculum_minus_{ref}"]["overall"], ref)
                         for ref in ("Uniform", "Anti"))
        lines.append(f"{context}, în agregat, {first}, iar {second}.")

    lines += [
        "",
        "## Metrici secundare E1",
        "",
        "Fiecare celulă arată, în ordine, procentele de episoade cu coliziune / deadlock / timeout. "
        "Categoriile se pot suprapune.",
        "",
        "| u | Grup | Curriculum | Uniform | Anti | Expert |",
        "|---:|:---|---:|---:|---:|---:|",
    ]
    for update in (phase1, endpoint):
        rows = {regime: [
            row["phase1_boundary"] if update == phase1 else row["checkpoint_metrics"][-1]
            for row in summary["runs"] if row["regime"] == regime
        ] for regime in REGIMES}
        rows["Expert"] = [summary["expert"]]
        for group, label in PANELS:
            values = [
                " / ".join(_percent(fmean(_group_metrics(row, group)[key] for row in records))
                           for key in SECONDARY)
                for records in rows.values()
            ]
            lines.append("| " + " | ".join([str(update), label, *values]) + " |")

    lines += [
        "",
        "## E2 — Generalizare la N = 10",
        "",
        f"Am evaluat la u = {endpoint} toate cele 15 politici și expertul pe aceleași 80 de scenarii "
        "admise din `heldout_n10`. Evaluarea este informativă. Timpul normalizat este raportul față de "
        "expert pe episoade reușite de ambii, apoi media pe semințele cu valori definite. Pentru regimuri, "
        "numărul de reușite comune însumează perechile politică–expert pe 5 × 80 de episoade.",
        "",
        "| Regim | Succes | Coliziuni | Deadlock | Timeout | Timp normalizat | Reușite comune |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for regime in REGIMES:
        row = heldout["summary_by_regime"][regime]
        values = {key: row[key]["mean"] for key in ("success", *SECONDARY, "normalized_time")}
        lines.append(_e2_row(regime, values, row["n_paired_success"]))
    expert = heldout["expert"]["by_n"]["10"]
    lines += [
        _e2_row("Expert", expert, expert["n_paired_success"]),
        "",
        "**DAgger: PARKED-E1.**",
        "",
        "[Figura E1 (PNG)](success_vs_updates.png) · [Figura E1 (PDF)](success_vs_updates.pdf) · "
        "[Rezultatele E2 pe semințe](heldout_n10_summary.json)",
        "",
    ]
    return "\n".join(lines)


def _e2_row(label: str, values: dict, paired: int) -> str:
    time = values["normalized_time"]
    cells = [_percent(values[key], 2) for key in ("success", *SECONDARY)]
    return "| " + " | ".join(
        [label, *cells, _number(time, 3) if time is not None else "neevaluabil", str(paired)]
    ) + " |"


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    heldout = json.loads((RESULTS / "heldout_n10_summary.json").read_text(encoding="utf-8"))
    RUNS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publish-", dir=RUNS) as tmp:
        staging = Path(tmp)
        plot(summary, staging)
        (staging / "report.md").write_text(report(summary, heldout), encoding="utf-8")
        for filename in ("success_vs_updates.png", "success_vs_updates.pdf", "report.md"):
            (staging / filename).replace(RESULTS / filename)


if __name__ == "__main__":
    main()
