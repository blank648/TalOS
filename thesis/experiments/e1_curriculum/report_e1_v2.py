"""CCR-05 metrics, contrasts and report derived from the recorded episodes."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np


E1 = "rollout_eval"
E2 = "heldout_n10"
CONTACTS = ("wall", "robot_robot", "simultaneous")
FRACTIONS = ("physical_success", "admissibility_violation", "deadlock", "timeout")
SEEDS = range(5)


def metrics(pairs: list[tuple[dict, dict]]) -> dict:
    count = len(pairs)
    times = [ep["finish_time"] / expert["finish_time"] for ep, expert in pairs
             if ep["physical_success"] and expert["physical_success"]]
    return dict(
        episodes=count,
        **{field: sum(ep[field] for ep, _ in pairs) / count for field in FRACTIONS},
        success_and_admissible=sum(ep["physical_success"] and not ep["admissibility_violation"]
                                   for ep, _ in pairs) / count,
        first_contact={kind: sum(ep["first_contact"] == kind for ep, _ in pairs) / count for kind in CONTACTS},
        eligible_pairs=len(times), normalized_time=fmean(times) if times else None,
    )


def block_metrics(episodes: list[dict], expert: list[dict]) -> dict:
    groups = defaultdict(list)
    for ep, reference in zip(episodes, expert, strict=True):
        groups[str(ep["n_agents"])].append((ep, reference))
    return {n: metrics(pairs) for n, pairs in groups.items()}


def _index(blocks: list[dict]) -> dict:
    return {(b["regime"], b["policy_seed"], b["split"], b["update"]): b for b in blocks}


def _success(block: dict, group: str) -> float:
    groups = block["by_n"]
    if group == "agregat":
        return (sum(row["physical_success"] * row["episodes"] for row in groups.values())
                / sum(row["episodes"] for row in groups.values()))
    return groups[group]["physical_success"]


def make_summary(provenance: dict, blocks: list[dict], phase1: int, endpoint: int) -> dict:
    index = _index(blocks)

    def contrast(reference: str, split: str, update: int, group: str) -> dict:
        deltas = [100 * (_success(index["Curriculum", s, split, update], group)
                         - _success(index[reference, s, split, update], group)) for s in SEEDS]
        return dict(by_seed_pp=deltas, mean_pp=fmean(deltas))

    primary = contrast("Uniform", E1, phase1, "5")
    deltas = np.array(primary["by_seed_pp"])
    draws = np.random.default_rng(0).integers(0, 5, size=(10000, 5))
    lo, hi = np.percentile(deltas[draws].mean(axis=1), [2.5, 97.5]).tolist()
    primary.update(ci95_pp=[lo, hi], verdict="avantaj" if lo > 0 else "dezavantaj" if hi < 0 else "neconcludent")

    expert = _success(index["expert", None, E1, None], "5")
    uniform = float(np.mean([_success(index["Uniform", s, E1, endpoint], "5") for s in SEEDS]))
    ratio = uniform / expert if expert else None
    gate = dict(ratio=ratio, verdict="neevaluabilă" if ratio is None else
                "DAgger: CUT" if ratio >= 0.8 else "PARKED-E1")

    secondary = []
    for split, updates, groups in ((E1, (phase1, endpoint), ("2", "5", "agregat")),
                                   (E2, (endpoint,), ("10",))):
        for update in updates:
            for group in groups:
                for reference in ("Uniform", "Anti"):
                    if (split, update, group, reference) == (E1, phase1, "5", "Uniform"):
                        continue  # This is the preregistered primary contrast.
                    secondary.append(dict(split=split, update=update, group=group, reference=reference,
                                          **contrast(reference, split, update, group)))
    return dict(provenance=provenance, evaluations=blocks, primary_contrast=primary,
                secondary_contrasts=secondary, **{"G-BC": gate})


def _report_table(index: dict, regimes: tuple[str, ...], split: str, update: int, groups: tuple[str, ...]) -> str:
    expert = index["expert", None, split, None]["episodes"]
    lines = [
        "| N | Regim | Episoade | Succes fizic | Succes ∧ admisibil | `admissibility_violation` | Wall | Robot–robot | Simultan | Deadlock | Timeout | Timp normalizat | Perechi eligibile |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in groups:
        for regime in ("expert", *regimes):
            runs = [expert] if regime == "expert" else [index[regime, s, split, update]["episodes"] for s in SEEDS]
            pairs = [(ep, ref) for run in runs for ep, ref in zip(run, expert, strict=True)
                     if group == "agregat" or str(ep["n_agents"]) == group]
            row = metrics(pairs)
            latency = row["normalized_time"]
            cells = [group, regime, str(row["episodes"])]
            cells += [f"{v:.2%}" for v in (
                row["physical_success"], row["success_and_admissible"], row["admissibility_violation"],
                *(row["first_contact"][kind] for kind in CONTACTS), row["deadlock"], row["timeout"],
            )]
            cells += ["neevaluabil" if latency is None else f"{latency:.4f}", str(row["eligible_pairs"])]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _plot(output: Path, index: dict, regimes: tuple[str, ...], updates: list[int], phase1: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for group, ax in zip(("2", "5"), axes, strict=True):
        for regime in regimes:
            values = [100 * fmean(_success(index[regime, seed, E1, u], group) for seed in SEEDS)
                      for u in updates]
            ax.plot(updates, values, marker="o", markersize=4, label=regime)
        ax.axhline(100 * _success(index["expert", None, E1, None], group),
                   linestyle=":", color="0.35", label="Expert")
        ax.axvline(phase1, linestyle="--", color="0.35", label=f"Frontiera u = {phase1}")
        ax.set(title=f"N = {group}", xlabel="Actualizări", ylim=(-3, 104), xticks=[0, phase1, 2400, updates[-1]])
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Succes fizic (%)")
    axes[0].legend(loc="lower right", fontsize="small", framealpha=0.95)
    fig.savefig(output / "success_vs_updates.png", dpi=180)
    fig.savefig(output / "success_vs_updates.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def write_report_and_figures(
    output: Path, summary: dict, regimes: tuple[str, ...], updates: list[int], phase1: int, endpoint: int,
) -> None:
    index = _index(summary["evaluations"])
    primary, gate = summary["primary_contrast"], summary["G-BC"]
    lo, hi = primary["ci95_pp"]
    deltas = ", ".join(f"{delta:+.2f}" for delta in primary["by_seed_pp"])
    ratio = "neevaluabil" if gate["ratio"] is None else f"{gate['ratio']:.4f}"
    sections = [
        "# CCR05-04 · E1-v2 și E2",
        "Coordonator **Prof. dr. Radu Tudor Ionescu**.",
        f"Commit de execuție `{summary['provenance']['execution_commit']}`. "
        "Benchmark istoric comun, reutilizat identic din CCR-04. Politicile au folosit normalizarea "
        "D2/train și masca `[3]` din checkpoint, fără zgomot DART la evaluare.",
        "## RQ1 și G-BC",
        f"**RQ1 — {primary['verdict']}.** La N=5 și u={phase1}, diferențele Curriculum − Uniform "
        f"în ordinea semințelor 0–4 sunt {deltas} pp. Media este {primary['mean_pp']:+.2f} pp. "
        f"IC 95% bootstrap percentilă pereche [{lo:+.2f}, {hi:+.2f}] pp (10.000 replicări, `rng=0`).",
        f"**G-BC — `{gate['verdict']}`.** La N=5 și u={endpoint}, raportul dintre succesul fizic Uniform "
        f"mediu și cel al expertului este {ratio}. Pragul preregistrat este 0,80.",
        "## Rezultate",
        "Fiecare politică a parcurs 50 de scenarii la N=2, 50 la N=5 și 80 la N=10. "
        "Ratele pe regim includ cele cinci semințe de antrenare. Coloana «Episoade» indică numitorul. "
        "Valorile pentru primul contact sunt procente din toate episoadele. Un episod poate avea "
        "un contact și apoi deadlock sau timeout pentru agenții rămași. Timpul normalizat este media "
        "rapoartelor până la ultima sosire, calculată pe toate perechile cu succes fizic pentru ambele politici, "
        "inclusiv la agregare.",
        f"### E1-v2 la u={phase1}",
        _report_table(index, regimes, E1, phase1, ("2", "5", "agregat")),
        f"### E1-v2 la u={endpoint}",
        _report_table(index, regimes, E1, endpoint, ("2", "5", "agregat")),
        f"### E2 pe `heldout_n10` la u={endpoint}",
        _report_table(index, regimes, E2, endpoint, ("10",)),
        "## Contraste secundare",
    ]
    lines = ["| Split | u | N | Contrast | Diferențe pe semințe (pp) | Media (pp) |",
             "|---|---:|---|---|---|---:|"]
    for row in summary["secondary_contrasts"]:
        paired = ", ".join(f"{delta:+.2f}" for delta in row["by_seed_pp"])
        lines.append(f"| {row['split']} | {row['update']} | {row['group']} | Curriculum − {row['reference']} | "
                     f"{paired} | {row['mean_pp']:+.2f} |")
    sections.extend(("\n".join(lines), "## Curbe de învățare",
                     "![Succes fizic mediu pe semințe în funcție de numărul de actualizări](success_vs_updates.png)",
                     "[Figura în format PDF](success_vs_updates.pdf) · [Rezultate pe episod](summary.json)"))
    (output / "report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    _plot(output, index, regimes, updates, phase1)
