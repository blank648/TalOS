"""Audit E3-SIM episode rows and derive the preregistered results."""

from itertools import product
from math import isfinite

import numpy as np

from experiments.e1_curriculum.report_e1_v2 import CONTACTS, FRACTIONS, metrics
from ml.eval.e3_rollout import LOT_SIZES, MODELS, MODES, POLICY_SEEDS, UPDATE, Lot, Lots


PARITY_FIELDS = ("n_agents", "seed", *FRACTIONS, "first_contact")
EPISODE_FIELDS = {*PARITY_FIELDS, "finish_time", "active_ticks", "veto_ticks"}
SECONDARY = (("T1a", "T1b"), ("S←1a", "BC"), ("S←1b", "BC"), ("S←1a", "S←1b"))


def block_key(block: dict) -> tuple[str, int, str, Lot]:
    return block["model"], block["policy_seed"], block["mode"], (block["split"], block["n_agents"])


def verify_ids(episodes: list[dict], ids: list[tuple[int, int]]) -> None:
    if (any(type(row["n_agents"]) is not int or type(row["seed"]) is not int for row in episodes)
            or [(row["n_agents"], row["seed"]) for row in episodes] != ids):
        raise ValueError("Episode IDs differ from the ordered preregistered lot")


def block_metrics(episodes: list[dict], experts: list[dict], mode: str) -> dict:
    if not episodes:
        raise ValueError("Empty evaluation block")
    for row in episodes:
        if (row.keys() != EPISODE_FIELDS or any(type(row[field]) is not bool for field in FRACTIONS)
                or row["first_contact"] not in (*CONTACTS, None)):
            raise ValueError(f"Invalid episode fields for scenario {row['seed']}")
        time = row["finish_time"]
        if row["physical_success"]:
            if type(time) not in (int, float) or not isfinite(time) or time <= 0:
                raise ValueError(f"Invalid finish time for scenario {row['seed']}")
        elif time is not None:
            raise ValueError(f"Unexpected finish time for scenario {row['seed']}")
        veto, active = row["veto_ticks"], row["active_ticks"]
        if (type(veto) is not int or type(active) is not int or not 0 <= veto <= active
                or (mode == "passthrough" and veto)):
            raise ValueError(f"Invalid shield counters for scenario {row['seed']}")

    active = sum(row["active_ticks"] for row in episodes)
    veto = sum(row["veto_ticks"] for row in episodes)
    if active <= 0:
        raise ValueError("Evaluation block has no active policy calls")
    return dict(
        **metrics(list(zip(episodes, experts, strict=True))),
        active_ticks=active, veto_ticks=veto, veto_tick_rate=veto / active,
        veto_episode_rate=sum(row["veto_ticks"] > 0 for row in episodes) / len(episodes),
    )


def _compare(actual: list[dict], reference: list[dict], fields: tuple[str, ...], context: str) -> int:
    for row, frozen in zip(actual, reference, strict=True):
        differences = {field: (row[field], frozen[field]) for field in fields if row[field] != frozen[field]}
        if differences:
            raise ValueError(f"BC parity mismatch ({context}, scenario={row['seed']}): {differences}")
    return len(actual)


def verify_bc_block(block: dict, ccr05: dict, c3: dict) -> tuple[int, int]:
    model, seed, mode, lot = block_key(block)
    if model != "BC":
        return 0, 0
    episodes = block["episodes"]
    label = f"{lot}, {mode}, policy_seed={seed}"
    ccr05_count = c3_count = 0
    if mode == "passthrough":
        ccr05_count = _compare(episodes, ccr05[lot, seed], PARITY_FIELDS, f"CCR-05 {label}")
    if lot[1] in (5, 10):
        c3_count = _compare(episodes, c3[lot, seed, mode], (*PARITY_FIELDS, "active_ticks", "veto_ticks"),
                            f"C3-02 {label}")
    return ccr05_count, c3_count


def _paired_differences(index: dict, left: str, right: str, lot: Lot, mode: str) -> list[float]:
    def successes(model: str, seed: int) -> int:
        return sum(row["physical_success"] for row in index[model, seed, mode, lot]["episodes"])

    return [100 * (successes(left, seed) - successes(right, seed)) / LOT_SIZES[lot]
            for seed in POLICY_SEEDS]


def primary_contrast(index: dict) -> dict:
    lot = ("rollout_eval", 5)
    mode = "passthrough"
    delta = np.asarray(_paired_differences(index, "S←1a", "S←1b", lot, mode))
    draws = np.random.default_rng(0).integers(0, len(delta), size=(10000, len(delta)))
    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist()
    return dict(
        rq="RQ2", n_agents=5, mode=mode, update=UPDATE, by_seed_order=list(POLICY_SEEDS),
        by_seed_pp=delta.tolist(), mean_pp=float(delta.mean()), ci95_pp=[lo, hi],
        verdict="avantaj" if lo > 0 else "dezavantaj" if hi < 0 else "neconcludent",
    )


def make_summary(
    provenance: dict, blocks: list[dict], *, expected_provenance: dict, lots: Lots,
    checkpoint_hashes: dict[tuple[str, int], str], experts: dict[Lot, list[dict]], ccr05: dict, c3: dict,
) -> dict:
    if provenance != expected_provenance:
        raise ValueError("Unexpected evaluation provenance")
    if {lot: len(ids) for lot, ids in lots.items()} != LOT_SIZES:
        raise ValueError("Unexpected preregistered lot matrix")
    expected = set(product(MODELS, POLICY_SEEDS, MODES, lots))
    index = {block_key(block): block for block in blocks}
    if set(index) != expected or len(blocks) != len(expected):
        raise ValueError("Incomplete, unknown or duplicate evaluation cell")

    for lot, ids in lots.items():
        verify_ids(experts[lot], ids)
    matched_ccr05 = matched_c3 = 0
    for (model, seed, mode, lot), block in index.items():
        if (type(seed) is not int or block["update"] != UPDATE
                or block["checkpoint_sha256"] != checkpoint_hashes[model, seed]):
            raise ValueError(f"Unexpected checkpoint metadata for {model}, seed={seed}")
        episodes = block["episodes"]
        verify_ids(episodes, lots[lot])
        derived = block_metrics(episodes, experts[lot], mode)
        if derived != block["metrics"]:
            raise ValueError(f"Episode metrics differ in {model}, seed={seed}, {mode}, {lot}")
        count_ccr05, count_c3 = verify_bc_block(block, ccr05, c3)
        matched_ccr05 += count_ccr05
        matched_c3 += count_c3

    if (matched_ccr05, matched_c3) != (900, 1300):
        raise ValueError("Incomplete BC parity audit")
    return dict(
        provenance=provenance, evaluations=blocks, primary_contrast=primary_contrast(index),
        bc_parity=dict(ccr05_matched=matched_ccr05, c3_02_matched=matched_c3, mismatches=0),
    )


def _format_signed(value: float) -> str:
    return f"{value:+.2f}".replace(".", ",")


def render_report(summary: dict, lots: Lots, experts: dict[Lot, list[dict]]) -> str:
    index = {block_key(block): block for block in summary["evaluations"]}
    rq2 = summary["primary_contrast"]
    lo, hi = rq2["ci95_pp"]
    seeds = " | ".join(_format_signed(value) for value in rq2["by_seed_pp"])
    lines = [
        "# CCR06-04 · Evaluarea E3-SIM",
        "",
        "**Coordonator** · Prof. dr. Radu Tudor Ionescu",
        "",
        f"Commit de execuție `{summary['provenance']['execution_commit']}`. "
        "Evaluare în SIM-1 pe loturile CCR-05 înghețate, la u = 3603, cu 150 de blocuri și 9.000 de "
        "episoade. Rularea a folosit CPU FP32, un fir Torch per proces și zero zgomot DART.",
        "",
        "Paritatea BC este **900/900** cu CCR-05 și **1.300/1.300** cu C3-02, cu zero abateri.",
        "",
        "## Contrastul primar RQ2",
        "",
        f"Verdict **{rq2['verdict']}** pentru S←1a − S←1b la N=5 în `passthrough`. "
        f"Diferența medie de succes fizic este **{_format_signed(rq2['mean_pp'])} pp**, "
        f"cu IC 95% **[{_format_signed(lo)}; {_format_signed(hi)}] pp**. "
        "Intervalul folosește 10.000 de replicări bootstrap percentilă, reeșantionate pe perechi "
        "de semințe cu generatorul NumPy inițializat cu 0.",
        "",
        "| Sămânță | 0 | 1 | 2 | 3 | 4 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Diferență (pp) | {seeds} |",
        "",
        "## Rezultate pe lot și mod",
        "",
        "Tabelele reunesc cele cinci semințe de politică. Toate episoadele intră în numitorul "
        "ratelor de episod, inclusiv cele cu abatere de admisibilitate. Timpul normalizat folosește "
        "perechile în care atât politica, cât și expertul au avut succes fizic. Rata veto/tick "
        "folosește apelurile active pe agent, iar rata veto/episod folosește episoadele cu cel puțin un veto.",
    ]
    for lot in lots:
        split, n_agents = lot
        header = (
            "| Model | Mod | Episoade | Succes fizic | Succes ∧ admisibil | Abatere admis. | "
            "Perete | Robot–robot | Simultan | Deadlock | Timeout | Perechi | Timp norm. | "
            "Veto | Tick-uri active | Veto/tick | Veto/episod |"
        )
        lines += ["", f"### N={n_agents} · `{split}`", "", header, "|---|---|" + "---:|" * 15]
        for mode, model in product(MODES, MODELS):
            episodes = [row for seed in POLICY_SEEDS for row in index[model, seed, mode, lot]["episodes"]]
            stats = block_metrics(episodes, experts[lot] * len(POLICY_SEEDS), mode)
            rates = (
                stats["physical_success"], stats["success_and_admissible"], stats["admissibility_violation"],
                *(stats["first_contact"][kind] for kind in CONTACTS), stats["deadlock"], stats["timeout"],
            )
            time = stats["normalized_time"]
            cells = [
                model, f"`{mode}`", str(stats["episodes"]),
                *(f"{rate:.2%}".replace(".", ",") for rate in rates), str(stats["eligible_pairs"]),
                "neevaluabil" if time is None else f"{time:.4f}".replace(".", ","),
                str(stats["veto_ticks"]), str(stats["active_ticks"]),
                *(f"{stats[field]:.2%}".replace(".", ",") for field in ("veto_tick_rate", "veto_episode_rate")),
            ]
            lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "", "## Contraste secundare", "",
        "Diferențe pereche de succes fizic în puncte procentuale, la N=10 în ambele moduri "
        "și sub scut la N=2 și N=5.",
        "",
        "| N | Mod | Contrast | S0 | S1 | S2 | S3 | S4 | Media (pp) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lot, mode in product(lots, MODES):
        if lot[1] != 10 and mode != "aegis_z1_follow":
            continue
        for left, right in SECONDARY:
            differences = _paired_differences(index, left, right, lot, mode)
            cells = [str(lot[1]), f"`{mode}`", f"{left} − {right}",
                     *(_format_signed(value) for value in differences), _format_signed(float(np.mean(differences)))]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
