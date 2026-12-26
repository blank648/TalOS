"""Publish the verified E1-topo scientific report and reproducible plots."""

from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.e1_topo.plan_e1_topo import DATA, RESULTS
from experiments.e1_topo.run_e1_topo import EVALUATIONS, execution_commit, matrix_keys, pooled_metrics
from tools.dod import (
    CCR07_BENCHMARK, CCR07_MODES, CCR07_REGIMES, CCR08_EVAL_CELLS, CCR08_LIMITATIONS, CCR08_TOPOLOGIES, REPO,
    _ccr08_contrasts, _ccr08_evaluation_blocks, _ccr08_experts, _ccr08_historical_comparisons,
    _ccr08_json, _ccr08_reference_blocks, _ccr08_report, audit_ccr08_training, check_ccr08_prereg,
)


POOL = "3+4+5-way"
UNAVAILABLE = "N/A — no frozen reference"
SHIELDED = "aegis_z1_follow"
BLOCK_FIELDS = ("topology", "n_agents", "update", "mode", "regime", "policy_seed")
TOPOLOGY_LABELS = {f"topo_{n}way": f"{n}-way" for n in (3, 4, 5)} | {POOL: POOL}
MODE_LABELS = {"passthrough": "Passthrough", SHIELDED: "AEGIS Z1 + follow"}
COLORS = {"Curriculum": "#006d77", "Uniform": "#c26515", "Anti": "#6550a0"}
ENGINEERING = (
    ("four_way_n5", "four_way_n5", "4-way N=5 physical success", ">= 236/250", 248, 250),
    ("four_way_n10", "four_way_n10", "4-way N=10 physical success", ">= 331/400", 351, 400),
    ("positive_gain", "five_way_n5", "5-way N=5 physical success, positive gain", ">= 186/250", 185, 250),
    ("recovery", "five_way_n5", "5-way N=5 physical success, recovery", ">= 223/250", 185, 250),
    ("wall_or_simultaneous", "wall_or_simultaneous", "5-way N=5 wall or simultaneous first contact", "<= 5/250", 8, 250),
    ("robot_robot_or_simultaneous", "robot_robot_or_simultaneous", "5-way N=5 robot-robot or simultaneous first contact",
     "<= 5/250", 47, 250),
)


def contrasts(blocks: dict, length: int, updates: int) -> tuple[list, dict]:
    """Estimate paired percentage-point deltas and bootstrap over matched training seeds."""
    cells = tuple(product((*CCR08_TOPOLOGIES, POOL), (2, 5), (length, updates), CCR07_MODES))
    cells += tuple(product(("topo_4way",), (10,), (updates,), CCR07_MODES))
    seeds = list(range(5))
    draws = np.random.default_rng(0).integers(0, 5, size=(10_000, 5))
    rows = []
    for (topology, n, update, mode), comparison in product(cells, ("Uniform", "Anti")):
        scope = CCR08_TOPOLOGIES if topology == POOL else (topology,)
        deltas = []
        for seed in seeds:
            pairs = [(left, right) for t in scope for left, right in zip(
                blocks[t, n, update, mode, "Curriculum", seed],
                blocks[t, n, update, mode, comparison, seed], strict=True)]
            if any(left["seed"] != right["seed"] for left, right in pairs):
                raise ValueError(f"Unmatched scenarios in the {topology} N={n} contrast")
            deltas.append(100 * sum(left["physical_success"] - right["physical_success"]
                                    for left, right in pairs) / len(pairs))
        by_seed = np.asarray(deltas, dtype=np.float64)
        lo, hi = np.percentile(by_seed[draws].mean(axis=1), [2.5, 97.5], method="linear")
        verdict = "Inconclusive"
        if lo > 0:
            verdict = "Curriculum advantage"
        elif hi < 0:
            verdict = "Curriculum disadvantage"
        rows.append(dict(topology=topology, n_agents=n, update=update, mode=mode, comparison=comparison,
                         primary=topology in ("topo_5way", POOL) and n == 5 and mode == "passthrough",
                         seed_order=seeds, by_seed_pp=by_seed.tolist(), mean_pp=float(by_seed.mean()),
                         ci95_pp=[float(lo), float(hi)], verdict=verdict))
    by_update = {str(u): all(row["ci95_pp"][0] > 0 for row in rows if row["primary"] and row["update"] == u)
                 for u in (length, updates)}
    return rows, dict(joint_positive=all(by_update.values()), by_update=by_update)


def historical_comparison(blocks: dict, lots: dict, updates: int) -> tuple[list, dict]:
    """Pair the final results with frozen E1-v2 results by scenario and training seed."""
    references = _ccr08_reference_blocks(lots)
    rows = []
    for (topology, n), mode, regime in product(CCR08_EVAL_CELLS, CCR07_MODES, CCR07_REGIMES):
        key = topology, n, mode, regime
        if (topology, n, mode) == ("topo_4way", 2, SHIELDED) and regime in ("Curriculum", "Anti"):
            paired = UNAVAILABLE
        else:
            paired = []
            for seed in range(5):
                actual = blocks[topology, n, updates, mode, regime, seed]
                reference = references[*key, seed]
                if [row["seed"] for row in actual] != [row["seed"] for row in reference]:
                    raise ValueError(f"Unmatched historical scenarios for {key}, seed {seed}")
                current = sum(row["physical_success"] for row in actual)
                prior = sum(row["physical_success"] for row in reference)
                paired.append(dict(seed=seed, episodes=len(actual), physical_success=current,
                                   reference_success=prior, delta_pp=100 * (current - prior) / len(actual)))
        rows.append(dict(topology=topology, n_agents=n, mode=mode, regime=regime, paired_by_seed=paired))

    four_n5, four_n10, five_n5 = (
        [row for seed in range(5) for row in blocks[topology, n, updates, SHIELDED, "Curriculum", seed]]
        for topology, n in (("topo_4way", 5), ("topo_4way", 10), ("topo_5way", 5))
    )
    counts = dict(
        four_way_n5=sum(row["physical_success"] for row in four_n5),
        four_way_n10=sum(row["physical_success"] for row in four_n10),
        five_way_n5=sum(row["physical_success"] for row in five_n5),
        wall_or_simultaneous=sum(row["first_contact"] in ("wall", "simultaneous") for row in five_n5),
        robot_robot_or_simultaneous=sum(row["first_contact"] in ("robot_robot", "simultaneous") for row in five_n5),
    )
    checks = dict(four_way_n5=counts["four_way_n5"] >= 236, four_way_n10=counts["four_way_n10"] >= 331,
                  positive_gain=counts["five_way_n5"] >= 186, recovery=counts["five_way_n5"] >= 223,
                  wall_or_simultaneous=counts["wall_or_simultaneous"] <= 5,
                  robot_robot_or_simultaneous=counts["robot_robot_or_simultaneous"] <= 5)
    return rows, dict(counts=counts, checks=checks)


def _table(headers, rows) -> str:
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (headers, ["---"] * len(headers), *rows))


def _checkpoint(update: int, length: int) -> str:
    return "\\|L\\|" if update == length else "U"


def _pooled_success_rows(summary: dict) -> list:
    values = {(b["topology"], b["n_agents"], b["update"], b["mode"], b["regime"]): b["metrics"]
              for b in summary["pooled"]}
    length, updates = summary["L"], summary["U"]
    rows = []
    for (topology, n), update, mode in product((*CCR08_EVAL_CELLS, (POOL, 2), (POOL, 5)),
                                               (length, updates), CCR07_MODES):
        if n == 10 and update != updates:
            continue
        scope = CCR08_TOPOLOGIES if topology == POOL else (topology,)
        successes = []
        for regime in CCR07_REGIMES:
            metrics = [values[t, n, update, mode, regime] for t in scope]
            count = sum(round(m["physical_success"] * m["episodes"]) for m in metrics)
            successes.append(f"{count}/{sum(m['episodes'] for m in metrics)}")
        rows.append((TOPOLOGY_LABELS[topology], n, _checkpoint(update, length), mode, *successes))
    return rows


def _contrast_row(row: dict, length: int) -> tuple:
    lo, hi = row["ci95_pp"]
    return (TOPOLOGY_LABELS[row["topology"]], row["n_agents"], _checkpoint(row["update"], length), row["mode"],
            f"Curriculum − {row['comparison']}", f"{row['mean_pp']:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", row["verdict"])


def _engineering_rows(retention: dict) -> list:
    counts, checks = retention["counts"], retention["checks"]
    return [(label, criterion, f"{counts[count_key]}/{n}", f"{reference}/{n}", "Met" if checks[check] else "Missed")
            for check, count_key, label, criterion, reference, n in ENGINEERING]


def _historical_cell(row: dict) -> str:
    pairs = row["paired_by_seed"]
    if pairs == UNAVAILABLE:
        return UNAVAILABLE
    current = sum(pair["physical_success"] for pair in pairs)
    prior = sum(pair["reference_success"] for pair in pairs)
    count = sum(pair["episodes"] for pair in pairs)
    return f"{current}/{count} vs {prior}/{count} ({100 * (current - prior) / count:+.1f} pp)"


def render_report(summary: dict) -> str:
    length, updates = summary["L"], summary["U"]
    run = summary["run"]
    findings = summary["rq1_topo"]
    primary = [row for row in summary["contrasts"] if row["primary"]]
    secondary = [row for row in summary["contrasts"] if not row["primary"]]
    resolved = [row for row in secondary if row["verdict"] != "Inconclusive"]
    large = sorted(resolved, key=lambda row: abs(row["mean_pp"]), reverse=True)[:8]
    contrast_header = ("Scope", "N", "Checkpoint", "Mode", "Contrast", "Mean (pp)", "95% interval (pp)", "Verdict")
    historical = {(row["topology"], row["n_agents"], row["mode"], row["regime"]): row for row in summary["historical"]}
    metric_rows = []
    short_rows = []
    for row in summary["pooled"]:
        m = row["metrics"]
        labels = (TOPOLOGY_LABELS[row["topology"]], row["n_agents"], _checkpoint(row["update"], length),
                  row["mode"], row["regime"])
        ratio = m["normalized_time"]
        metric_rows.append((*labels, f"{m['admissibility_violation']:.1%}", f"{m['success_and_admissible']:.1%}",
                            f"{m['deadlock']:.1%}", f"{m['timeout']:.1%}",
                            *(f"{m['first_contact'][kind]:.1%}" for kind in ("wall", "robot_robot", "simultaneous")),
                            f"{m['veto_tick_rate']:.2%}", f"{m['veto_episode_rate']:.1%}",
                            f"{ratio:.3f}" if ratio is not None else "—", m["eligible_pairs"]))
        if row["topology"] == "topo_5way":
            short = row["short_deadline_metrics"]
            short_rows.append((*labels[1:], 30 + 9 * row["n_agents"],
                               *(f"{short[key]:.1%}" for key in ("physical_success", "collision", "deadlock", "timeout"))))

    collection = summary["d3_collection"]
    totals = sum(row["candidates"] for row in collection), sum(row["accepted"] for row in collection)
    advantages = sum(row["verdict"] == "Curriculum advantage" for row in secondary)
    disadvantages = sum(row["verdict"] == "Curriculum disadvantage" for row in secondary)
    joint_text = "met" if findings["joint_positive"] else "did not meet"
    phase_text = ["met" if findings["by_update"][str(u)] else "did not meet" for u in (length, updates)]
    sections = [
        "# E1-topo frozen evaluation",
        "Thesis coordinator **Prof. dr. Radu Tudor Ionescu**.",
        "## Protocol and provenance",
        f"The evaluation replayed {len(summary['evaluations'])} policy blocks and 20,400 policy episodes over "
        f"380 frozen expert-admitted scenarios. All 15 PolicyNet runs used matched D3 exposure, initialization and "
        f"optimization budgets. The Phase-1 boundary was $|L| = {length:,}$ and the final update was $U = {updates:,}$. "
        "The 4-way N=10 lot was evaluated at U. Each policy used CPU FP32 PyTorch eval mode with gradients disabled, "
        "one Torch thread per worker, D3 normalization and observation index 3 masked after normalization. "
        "DART noise, training updates, re-admission, exclusions and changes to scenario order were all zero.",
        f"Execution commit `{summary['provenance']['execution_commit']}`. Preregistration commit "
        f"`{summary['provenance']['prereg_commit']}` and SHA-256 `{summary['provenance']['prereg_sha256']}`. "
        f"The evaluation took {run['wall_seconds']:.1f} seconds through matrix validation with {run['workers']} workers, "
        f"including {run['rollout_seconds']:.1f} seconds for rollout execution. "
        "The [machine-readable results](summary.json) include every ordered episode, per-seed block and aggregate.",
        "## Pooled physical success",
        "Each cell pools successful episodes over the five training seeds. The 3+4+5-way rows also pool the three "
        "topologies at the given fleet size. The denominator includes every policy episode, including episodes with "
        "an admissibility violation. The 4-way N=10 scenarios are held out at the fleet-size level.",
        _table(("Topology", "N", "Checkpoint", "Mode", *CCR07_REGIMES), _pooled_success_rows(summary)),
        "[Physical success figure (PNG)](physical_success.png) · [PDF](physical_success.pdf)",
        "## RQ1-topo primary contrasts",
        "For each training seed, the paired delta is the physical-success difference in percentage points on the same "
        "scenarios. The mean is over seeds 0–4. The 95% intervals are the linear 2.5th and 97.5th percentiles of "
        "10,000 paired seed-bootstrap means drawn with NumPy generator seed 0. The joint rule requires all eight "
        "lower bounds to exceed zero. Each checkpoint rule requires all four lower bounds for that checkpoint to exceed zero.",
        _table(contrast_header, [_contrast_row(row, length) for row in primary]),
        f"The results **{joint_text}** the joint positive RQ1-topo criterion. They **{phase_text[0]}** the positive "
        f"criterion at $|L|$ and **{phase_text[1]}** it at U.",
        "[Primary contrast figure (PNG)](primary_contrasts.png) · [PDF](primary_contrasts.pdf)",
        "## Secondary contrasts",
        f"Among the 60 secondary contrasts, {advantages} show a Curriculum advantage, {disadvantages} show a Curriculum "
        f"disadvantage and {60 - len(resolved)} are inconclusive under the preregistered interval rule. "
        "The machine-readable results contain all secondary contrasts and their per-seed deltas.",
    ]
    if large:
        sections += ["Up to eight secondary contrasts with a directional interval are shown below, ordered by absolute mean delta.",
                     _table(contrast_header, [_contrast_row(row, length) for row in large])]
    sections += [
        "## Matched-seed historical comparison",
        "Final E1-topo results at U are paired by training seed and scenario with frozen E1-v2 results at update 3,603. "
        "The table shows pooled current and frozen success counts with their difference in percentage points. "
        "The 4-way N=2 shielded Uniform comparison uses the frozen E3 BC reference of 247/250. Historical reruns were zero.",
        _table(("Topology", "N", "Mode", *CCR07_REGIMES), [
            (TOPOLOGY_LABELS[topology], n, mode,
             *(_historical_cell(historical[topology, n, mode, regime]) for regime in CCR07_REGIMES))
            for (topology, n), mode in product(CCR08_EVAL_CELLS, CCR07_MODES)]),
        "### Descriptive engineering checks",
        "The six criteria apply to final Curriculum with `aegis_z1_follow`. Simultaneous first contact counts in both "
        "applicable engineering categories. These criteria describe engineering performance. G9 assesses methodological integrity.",
        _table(("Measurement", "Criterion", "E1-topo", "Frozen E1-v2", "Result"), _engineering_rows(summary["retention"])),
        "## Pooled outcome and intervention metrics",
        "Episode rates use the full cell denominator. A veto episode has at least one post-start veto. The veto tick rate "
        "uses post-start active agent ticks. First-contact categories are exclusive here. The completion-time ratio is "
        "the mean of policy time divided by frozen expert time over paired physical successes. A dash denotes zero eligible pairs.",
        _table(("Topology", "N", "Checkpoint", "Mode", "Regime", "Admission violation", "Successful and admissible",
                "Deadlock", "Timeout", "Wall", "Robot-robot", "Simultaneous", "Veto per tick", "Veto per episode",
                "Time ratio", "Pairs"), metric_rows),
        "## 5-way short-deadline diagnostics",
        "Snapshots use the same trajectories at 48 and 75 seconds for N=2 and N=5. The primary metrics use 60 and 105 seconds.",
        _table(("N", "Checkpoint", "Mode", "Regime", "Deadline (s)", "Physical success", "Collision", "Deadlock", "Timeout"),
               short_rows),
        "## Admission and rejection",
        "The frozen expert references cover each of the 380 scenarios. The admission counts below describe the "
        "construction of the frozen lots. The 4-way scenario lists provide the admitted IDs. Policy-side admission "
        "violations are reported above and in the per-seed results.",
        _table(("Topology", "N", "Admitted", "Expert candidates rejected"), [
            (TOPOLOGY_LABELS[row["topology"]], row["n_agents"], row["admitted"],
             row["rejected"] if row["rejected"] is not None else "Unavailable in frozen lot")
            for row in summary["frozen_admission"]]),
        f"D3 retained {totals[1]:,} of {totals[0]:,} candidates. Nominal admission rejection uses all candidates. "
        "DART rejection is conditional on replay. Total rejection includes every candidate that did not enter D3.",
        _table(("Topology", "N", "Candidates", "Accepted", "DART replays", "Nominal rejection", "DART rejection",
                "Total rejection", "Historical nominal ceiling exceeded"), [
            (TOPOLOGY_LABELS[row["topology"]], row["N"], row["candidates"], row["accepted"], row["dart_collections"],
             f"{row['r_nominal']:.1%}", f"{row['r_DART']:.1%}", f"{row['r_total']:.1%}",
             "—" if row["historical_nominal_ceiling"] is None else ("Yes" if row["exceeds_historical_nominal_ceiling"] else "No"))
            for row in collection]),
        "## Preregistered limitations",
        *CCR08_LIMITATIONS,
    ]
    return "\n\n".join(sections) + "\n"


def render_plots(root: Path, summary: dict) -> None:
    """Render both publication figures in raster and vector formats."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.facecolor": "white"})
    length, updates = summary["L"], summary["U"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
    values = {(b["topology"], b["n_agents"], b["update"], b["mode"], b["regime"]): b["metrics"]["physical_success"]
              for b in summary["pooled"]}
    for i, update in enumerate((length, updates)):
        for j, mode in enumerate(CCR07_MODES):
            ax = axes[i, j]
            cells = [cell for cell in CCR08_EVAL_CELLS if cell[1] != 10 or update == updates]
            for offset, regime in zip((-0.19, 0, 0.19), CCR07_REGIMES, strict=True):
                ax.scatter([100 * values[*cell, update, mode, regime] for cell in cells],
                           np.arange(len(cells)) + offset, color=COLORS[regime], s=28, label=regime, zorder=3)
            ax.set(yticks=range(len(cells)), yticklabels=[f"{TOPOLOGY_LABELS[t]} · N={n}" for t, n in cells],
                   xlim=(-2, 102), title=f"{'Phase-1 boundary' if update == length else 'Final update'} · {MODE_LABELS[mode]}")
            ax.invert_yaxis()
            ax.grid(axis="x", color="#dbe1e6", linewidth=0.7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.supxlabel("Physical success (% of policy episodes)")
    fig.suptitle("Frozen evaluation physical success", weight="bold")
    _save_plots(fig, root / "physical_success")
    plt.close(fig)

    rows = sorted((row for row in summary["contrasts"] if row["primary"]),
                  key=lambda r: (r["update"], r["topology"] == POOL, r["comparison"] == "Anti"))
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for i, row in enumerate(rows):
        lo, hi = row["ci95_pp"]
        color = COLORS[row["comparison"]]
        ax.hlines(i, lo, hi, color=color, linewidth=1.6)
        ax.scatter(row["mean_pp"], i, color=color, s=30, zorder=3)
    ax.axvline(0, color="#526476", linestyle="--", linewidth=1)
    ax.set(yticks=range(len(rows)), yticklabels=[
        f"{'|L|' if row['update'] == length else 'U'} · {TOPOLOGY_LABELS[row['topology']]} · vs {row['comparison']}"
        for row in rows], xlabel="Curriculum minus comparator (percentage points)")
    ax.invert_yaxis()
    ax.grid(axis="x", color="#dbe1e6", linewidth=0.7)
    fig.suptitle("RQ1-topo paired physical success contrasts", weight="bold")
    ax.set_title("N=5 · Passthrough · Paired 95% seed-bootstrap intervals", fontsize=10)
    _save_plots(fig, root / "primary_contrasts")
    plt.close(fig)


def _save_plots(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})


def publish_report() -> None:
    head = execution_commit()
    run = _ccr08_json(EVALUATIONS.parent, EVALUATIONS.name)
    provenance, lots = check_ccr08_prereg(require_empty=False, run=run["provenance"])
    if provenance["execution_commit"] != head:
        raise ValueError("Report generation requires the original evaluation execution commit")
    length, updates, digests, norm_digest = audit_ccr08_training()
    evaluations = run["evaluations"]
    if (run["L"], run["U"]) != (length, updates) or tuple(
        tuple(row[name] for name in BLOCK_FIELDS) for row in evaluations
    ) != matrix_keys(length, updates):
        raise ValueError("The recorded evaluation budget or policy block order has changed")
    summary = dict(
        L=length, U=updates, provenance=provenance,
        run={name: run[name] for name in ("workers", "torch_threads_per_worker", "rollout_seconds", "wall_seconds")},
        evaluations=evaluations, pooled=pooled_metrics(evaluations, _ccr08_experts(lots)),
        d3_collection=_ccr08_json(DATA, "manifest.json")["cell_rates"],
    )
    benchmark = _ccr08_json(REPO, CCR07_BENCHMARK)
    rejections = {(row["topology"], row["n_agents"]): row["n_rejected"] for row in benchmark["lots"]}
    summary["frozen_admission"] = [dict(topology=t, n_agents=n, admitted=len(lots[t, n]), rejected=rejections.get((t, n)))
                                    for t, n in CCR08_EVAL_CELLS]
    blocks = _ccr08_evaluation_blocks(summary, lots, digests, norm_digest, updates)
    summary["contrasts"], summary["rq1_topo"] = contrasts(blocks, length, updates)
    summary["historical"], summary["retention"] = historical_comparison(blocks, lots, updates)
    _ccr08_contrasts(summary, blocks, length, updates)
    _ccr08_historical_comparisons(summary, blocks, lots, updates)
    summary["methodological_status"] = "PASS"
    with TemporaryDirectory(prefix="e1-topo-report-") as temp:
        staging = Path(temp) / "e1_topo"
        staging.mkdir()
        with (staging / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
        (staging / "report.md").write_text(render_report(summary), encoding="utf-8")
        render_plots(staging, summary)
        if execution_commit() != head:
            raise ValueError("Execution commit changed during report generation")
        staging.rename(RESULTS)
    _ccr08_report(RESULTS, summary)
    print("Published the E1-topo summary, scientific report and two paired PNG/PDF plots.", flush=True)


if __name__ == "__main__":
    publish_report()
