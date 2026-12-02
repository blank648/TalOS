"""Execută factorialul preregistrat CCR-04 și reia rulările de la cache-ul atomic."""

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from ml.curriculum.batches import build_batch_plans
from ml.dataset.filter_d1 import load_config as load_d1_config
from ml.dataset.schema import file_sha256, load_config, verify_dataset
from ml.eval.rollout import (
    AdmittedScenario,
    EpisodeMetrics,
    MotionMetrics,
    RolloutReport,
    evaluate_policy,
    select_e1_baseline_scenarios,
)
from ml.train_bc import train_bc
from sim2d.scenario import sample_scenario
from sim2d.sim import Status


THESIS = Path(__file__).resolve().parents[2]
RUNS = THESIS / "runs/ccr04_d1"
RESULTS = THESIS / "results/ccr04_d1"
PREREG = THESIS / "experiments/e1_curriculum/prereg_ccr04.md"
SEEDS = range(5)
GROUPS = ("5", "2")
CELLS = {"S00": ("d0", ()), "S01": ("d0", (3,)), "S10": ("d1", ()), "S11": ("d1", (3,))}
CAPS = (398, 401, 400)
PHASE1 = 1199
U = 3597
CHECKPOINTS = (360, 719, 1079, 1439, 1798, 2158, 2518, 2878, 3237, 3597)
OUTCOMES = ("success", "collisions", "deadlock", "timeout", "normalized_time")
MOTION = {"first_start": "Prima pornire", "first_restart": "Prima repornire"}
SPEEDS = {"v_cmd": "v_cmd", "v_app": "u_app.v", "v_act": "v_act"}
EFFECTS = {
    "S10-S00": {"S10": 1, "S00": -1},
    "S11-S01": {"S11": 1, "S01": -1},
    "S01-S00": {"S01": 1, "S00": -1},
    "S11-S10": {"S11": 1, "S10": -1},
    "(S11-S10)-(S01-S00)": {"S11": 1, "S10": -1, "S01": -1, "S00": 1},
}
CACHE_VERSION = 1


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=RUNS, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def dataset_provenance() -> dict:
    configs = THESIS / "configs"
    d0_config = load_config(configs / "dataset_d0.yaml")
    d1_config = load_d1_config(configs / "dataset_d1.yaml", d0_config)
    roots = {name: THESIS / "data" / name for name in ("d0", "d1")}
    hashes = {name: file_sha256(root / "manifest.json") for name, root in roots.items()}
    if hashes["d0"] != "f1c462c149ddffb293aab41488a21f37c59a961b831ca44f34d167f39a3d89f1":
        raise ValueError("Manifestul D0 diferă de referința înghețată.")
    d0, d1 = (read_json(root / "manifest.json") for root in roots.values())
    verify_dataset(roots["d0"], d0, d0_config)
    verify_dataset(roots["d1"], d1, d1_config)
    if d1["source_dataset_id"] != "d0" or d1["source_manifest_sha256"] != hashes["d0"]:
        raise ValueError("Proveniența D1 diferă de referința D0.")
    counts = {"train": (19941, 307128), "val": (1590, 29272),
              "test": (1701, 28620), "heldout_n10": (12167, 452046)}
    for split, (removed, kept) in counts.items():
        if (d0["splits"][split]["frames"], d1["splits"][split]["frames"],
                d1["removed_frames_by_split"][split]) != (removed + kept, kept, removed):
            raise ValueError(f"{split}: contoarele D0/D1 diferă de preînregistrare.")
    return {"manifest_sha256": hashes, "prereg_sha256": file_sha256(PREREG)}


def source_signature(paths: list[Path]) -> str:
    values = [(path.relative_to(THESIS).as_posix(), file_sha256(path)) for path in sorted(paths)]
    return sha256(json.dumps(values).encode()).hexdigest()


def evaluation_source() -> str:
    return source_signature([
        *(THESIS / "sim2d").rglob("*.py"),
        THESIS / "configs/robot.yaml",
        THESIS / "configs/sim.yaml",
        THESIS / "ml/eval/rollout.py",
        THESIS / "ml/models/policy.py",
    ])


def scenario_lot(source: str) -> tuple[AdmittedScenario, ...]:
    cache = RUNS / "scenarios.json"
    signature = dict(version=CACHE_VERSION, source=source, numpy=np.__version__)
    if cache.exists():
        saved = read_json(cache)
        if saved["signature"] != signature:
            raise ValueError(f"Intrările lotului diferă de cache-ul {cache}.")
        scenarios = tuple(
            AdmittedScenario(
                sample_scenario(row["seed"], row["n_agents"]),
                EpisodeMetrics(**dict(row, outcomes=tuple(
                    (agent, Status(status)) for agent, status in row["outcomes"]
                ))),
            )
            for row in saved["expert_episodes"]
        )
    else:
        print("Selectez lotul înghețat rollout_eval.", flush=True)
        scenarios = select_e1_baseline_scenarios()
        write_json(cache, dict(signature=signature, expert_episodes=[asdict(item.expert) for item in scenarios]))
    pairs = [(item.expert.n_agents, item.expert.seed) for item in scenarios]
    if Counter(n for n, _ in pairs) != {2: 50, 5: 50} or len({seed for _, seed in pairs}) != 100:
        raise ValueError("Lotul trebuie să conțină 100 de semințe distincte, câte 50 la N=2 și N=5.")
    return scenarios


def speed_stats(samples: np.ndarray) -> dict:
    if not len(samples):
        return {speed: dict(n=0, mean=None, min=None, max=None) for speed in SPEEDS}
    return {
        speed: dict(n=len(samples), mean=mean, min=low, max=high)
        for speed, mean, low, high in zip(SPEEDS, samples.mean(axis=0).tolist(),
                                         samples.min(axis=0).tolist(), samples.max(axis=0).tolist(), strict=True)
    }


def compact_motion(agents, name: str, totals: MotionMetrics) -> dict:
    windows = [
        np.array([(sample.v_cmd, sample.v_app, sample.v_act) for sample in motion.window])
        for agent in agents if (motion := getattr(agent, name)) is not None
    ]
    return dict(
        **asdict(totals),
        ineligible=len(agents) - totals.eligible,
        within_1s=round((totals.fraction_within_1s or 0) * totals.eligible),
        at_opportunity=speed_stats(np.array([window[0] for window in windows])),
        available_window=speed_stats(np.concatenate(windows) if windows else np.empty((0, len(SPEEDS)))),
    )


def compact_metrics(report: RolloutReport) -> dict:
    diagnostics = report.diagnostics
    if diagnostics is None:
        raise ValueError("Evaluarea trebuie să includă diagnostice de pornire și repornire.")
    groups = {"overall": diagnostics.episodes}
    groups.update({n: [ep for ep in diagnostics.episodes if ep.n_agents == int(n)] for n in GROUPS})
    motion = {}
    for group, episodes in groups.items():
        agents = [agent for episode in episodes for agent in episode.agents]
        totals = diagnostics.overall if group == "overall" else diagnostics.by_n[int(group)]
        motion[group] = {name: compact_motion(agents, name, getattr(totals, name)) for name in MOTION}
    return dict(
        overall=asdict(report.overall),
        by_n={str(n): asdict(metrics) for n, metrics in report.by_n.items()},
        diagnostics=dict(overall=motion["overall"], by_n={n: motion[n] for n in GROUPS}),
    )


def evaluate_cached(cache: Path, signature: dict, scenarios, policy, workers: int) -> dict:
    if cache.exists():
        saved = read_json(cache)
        if saved["signature"] == signature:
            print(f"{cache.relative_to(RUNS)}: evaluare din cache.", flush=True)
            return saved["metrics"]
    print(f"{cache.relative_to(RUNS)}: evaluare cu {workers} procese.", flush=True)
    report = evaluate_policy(scenarios, policy, collect_diagnostics=True, workers=workers)
    if policy is None and report.episodes != tuple(item.expert for item in scenarios):
        raise ValueError("Evaluarea diagnostică a expertului a schimbat metricile sau traiectoriile.")
    metrics = compact_metrics(report)
    write_json(cache, dict(signature=signature, metrics=metrics))
    return metrics


def train_and_evaluate(
    cell: str, seed: int, plan, training_signature: dict, evaluation_signature: dict, scenarios, workers: int,
) -> dict:
    dataset_id, mask = CELLS[cell]
    run_dir = RUNS / cell / f"seed_{seed}"
    cache_dir = RUNS / "evaluations" / cell / f"seed_{seed}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = cache_dir / "training.json"
    if provenance_path.exists() and read_json(provenance_path) != training_signature:
        raise ValueError(f"Intrările antrenării diferă de cache-ul {provenance_path}.")
    if not provenance_path.exists():
        if run_dir.exists():
            raise ValueError(f"Antrenare fără proveniență în {run_dir}.")
        write_json(provenance_path, training_signature)

    started = monotonic()
    if not run_dir.exists():
        print(f"{cell} seed={seed}: antrenez {U} actualizări.", flush=True)
        train_bc(THESIS / "data" / dataset_id, run_dir, regime="Uniform", seed=seed,
                 masked_obs_indices=mask, max_third_batches=CAPS)
    trained = read_json(run_dir / "summary.json")
    record = dict(
        seed=seed, regime="Uniform", masked_obs_indices=list(mask), U=U, phase1_end_update=PHASE1,
        omitted_batches=list(plan.omitted_batches), batch_multiset_hash=plan.batch_multiset_hash,
        batch_sequence_hash=plan.batch_sequence_hash, dropped_frames=plan.dropped_frames,
    )
    checkpoints = {u: run_dir / f"checkpoint_{u:06d}.pt" for u in CHECKPOINTS}
    if (any(trained.get(key) != value for key, value in record.items())
            or trained["checkpoints"] != [dict(update=u, path=p.name) for u, p in checkpoints.items()]
            or set(run_dir.glob("*.pt")) != set(checkpoints.values())
            or any(not path.is_file() or path.stat().st_size == 0 for path in checkpoints.values())):
        raise ValueError(f"Antrenarea nu corespunde planului înghețat în {run_dir}.")

    # Keep trainer-native checkpoint names intact for S2-05. Expose the
    # endpoint spelling requested by CCR-04 separately, without copying weights.
    endpoint = checkpoints[U]
    alias = cache_dir / f"checkpoint_{U}.pt"
    if not alias.is_symlink():
        alias.symlink_to(os.path.relpath(endpoint, cache_dir))
    if alias.resolve() != endpoint:
        raise ValueError(f"Aliasul {alias} nu indică endpoint-ul {endpoint}.")
    signature = dict(evaluation_signature, endpoint_sha256=file_sha256(endpoint))
    metrics = evaluate_cached(cache_dir / "endpoint.json", signature, scenarios, alias, workers)
    print(f"{cell} seed={seed}: complet în {monotonic() - started:.1f} s.", flush=True)
    return dict(
        record, dataset_id=dataset_id, run_dir=run_dir.relative_to(THESIS).as_posix(),
        checkpoints=list(CHECKPOINTS),
        checkpoint_metrics=[dict(update=U, path=endpoint.relative_to(THESIS).as_posix(), **metrics)],
    )


def describe(values: dict) -> dict:
    available = [value for value in values.values() if value is not None]
    return dict(by_seed=values, n=len(available), mean=fmean(available) if available else None,
                min=min(available, default=None), max=max(available, default=None))


def pool_motion(rows: list[dict]) -> dict:
    eligible = sum(row["eligible"] for row in rows)
    within_1s = sum(row["within_1s"] for row in rows)
    pooled = dict(
        eligible=eligible, ineligible=sum(row["ineligible"] for row in rows),
        within_1s=within_1s, fraction_within_1s=within_1s / eligible if eligible else None,
        blocked_at_end=sum(row["blocked_at_end"] for row in rows),
    )
    for window in ("at_opportunity", "available_window"):
        pooled[window] = {}
        for speed in SPEEDS:
            samples = [row[window][speed] for row in rows if row[window][speed]["n"]]
            count = sum(item["n"] for item in samples)
            pooled[window][speed] = dict(
                n=count, mean=sum(item["n"] * item["mean"] for item in samples) / count if count else None,
                min=min((item["min"] for item in samples), default=None),
                max=max((item["max"] for item in samples), default=None),
            )
    return pooled


def paired_effect(by_cell: dict, weights: dict, outcome: str, scale: int) -> dict:
    deltas = {}
    for seed in map(str, SEEDS):
        terms = [(weight, by_cell[cell][outcome]["by_seed"][seed]) for cell, weight in weights.items()]
        deltas[seed] = scale * sum(weight * value for weight, value in terms) if all(
            value is not None for _, value in terms
        ) else None
    return describe(deltas)


def summarize(by_cell: dict) -> dict:
    cells, effects = {}, {}
    for n in GROUPS:
        cells[n] = {}
        for cell, rows in by_cell.items():
            endpoint = {str(row["seed"]): row["checkpoint_metrics"][-1] for row in rows}
            outcomes = {key: describe({seed: row["by_n"][n][key] for seed, row in endpoint.items()})
                        for key in OUTCOMES}
            diagnostics = {name: pool_motion([row["diagnostics"]["by_n"][n][name] for row in endpoint.values()])
                           for name in MOTION}
            cells[n][cell] = dict(outcomes, diagnostics=diagnostics)
        effects[n] = {
            label: {**{f"{outcome}_pp": paired_effect(cells[n], weights, outcome, 100)
                       for outcome in OUTCOMES[:-1]},
                    "normalized_time": paired_effect(cells[n], weights, "normalized_time", 1)}
            for label, weights in EFFECTS.items()
        }

    n5 = cells["5"]
    success = {cell: n5[cell]["success"]["by_seed"] for cell in CELLS}
    deltas = 100 * np.array([success["S11"][str(s)] - success["S00"][str(s)] for s in SEEDS])
    indices = np.random.default_rng(0).integers(0, 5, size=(10000, 5))
    gain = np.mean([success["S11"][str(s)] - success["S10"][str(s)] for s in SEEDS]) * 100
    return dict(
        cells=cells, factorial_effects=effects,
        primary_contrast=dict(by_seed=dict(zip(map(str, SEEDS), deltas.tolist(), strict=True)),
                              mean_pp=float(deltas.mean()),
                              ci95=np.percentile(deltas[indices].mean(axis=1), [2.5, 97.5]).tolist()),
        d1_mask_gain_pp=float(gain),
        selected_d1_masked_obs_indices=[] if round(gain, 10) <= 5.0 else [3],
    )


def run(workers: int) -> dict:
    started = monotonic()
    print("Verific integritatea dataseturilor D0 și D1.", flush=True)
    provenance = dataset_provenance()
    sim_source = evaluation_source()
    scenarios = scenario_lot(sim_source)
    lot = [
        dict(n_agents=item.expert.n_agents, seed=item.expert.seed,
             expert_trajectory_sha256=item.expert.trajectory_sha256)
        for item in scenarios
    ]
    evaluation_signature = dict(
        version=CACHE_VERSION, source=sim_source, torch=str(torch.__version__), numpy=np.__version__,
        lot_sha256=sha256(json.dumps(lot, sort_keys=True).encode()).hexdigest(),
    )
    expert = evaluate_cached(RUNS / "expert.json", evaluation_signature, scenarios, None, workers)
    training_source = source_signature([
        THESIS / "ml/curriculum/batches.py", THESIS / "ml/models/policy.py", THESIS / "ml/train_bc.py",
    ])
    by_cell = {cell: [] for cell in CELLS}
    for dataset_id, seed in product(("d0", "d1"), SEEDS):
        plan = build_batch_plans(THESIS / "data" / dataset_id, batch_seed=seed, max_third_batches=CAPS)["Uniform"]
        if (plan.third_batch_counts, plan.phase1_end_update, plan.total_updates,
                plan.checkpoint_updates) != (CAPS, PHASE1, U, CHECKPOINTS):
            raise ValueError(f"{dataset_id} seed={seed}: planul CUR-1 diferă de preînregistrare.")
        training_signature = dict(
            version=CACHE_VERSION, source=training_source, torch=str(torch.__version__), numpy=np.__version__,
            manifest_sha256=provenance["manifest_sha256"][dataset_id],
        )
        for cell, (dataset, mask) in CELLS.items():
            if dataset == dataset_id:
                by_cell[cell].append(train_and_evaluate(
                    cell, seed, plan, dict(training_signature, seed=seed, mask=list(mask)),
                    evaluation_signature, scenarios, workers,
                ))
    print(f"Toate evaluările sunt complete după {monotonic() - started:.1f} s.", flush=True)
    return dict(
        **provenance, scenarios=lot, expert=expert,
        runs=[row for rows in by_cell.values() for row in rows], **summarize(by_cell),
    )


def format_number(value: float | None, decimals: int = 2, *, signed: bool = False) -> str:
    if value is None:
        return "neevaluabilă"
    if round(value, decimals) == 0:
        value = 0.0
    return format(value, f"{'+' if signed and value else ''}.{decimals}f").replace(".", ",")


def percent(value: float | None) -> str:
    return format_number(value * 100, 1) + "%" if value is not None else "neevaluabilă"


def report_text(summary: dict) -> str:
    primary = summary["primary_contrast"]
    deltas = [format_number(value, signed=True) for value in primary["by_seed"].values()]
    low, high = map(format_number, primary["ci95"])
    gain = summary["d1_mask_gain_pp"]
    selected = summary["selected_d1_masked_obs_indices"]
    arm = "D1 cu mască [3]" if selected else "D1 fără mască"
    relation = ">" if selected else "≤"
    lines = [
        "# Poarta G-D1 — factorialul CCR-04",
        "",
        "Coordonatorul licenței este Prof. dr. Radu Tudor Ionescu.",
        "",
        f"La N = 5, contrastul primar S11 − S00 este **{format_number(primary['mean_pp'], signed=True)} pp** "
        f"(IC 95% bootstrap pereche **[{low}; {high}] pp**). "
        f"Brațul selectat pentru S2-05 este **{arm}**.",
        "",
        "## Protocol și contrast primar",
        "",
        "Factorialul combină dataseturile D0 și D1 cu masca vidă și masca [3] aplicată după "
        "normalizarea cu statisticile datasetului propriu. Cele 20 de antrenări `Uniform` "
        "folosesc semințele 0–4, câte 1.199 de minibatch-uri în Faza 1 și 3.597 de actualizări "
        "per politică (71.940 în total). Fiecare politică la u = 3.597 și expertul au fost evaluați "
        "pe același lot `rollout_eval`, cu 50 de scenarii la N = 5 și 50 la N = 2.",
        "",
        "| Sămânță | S00, succes | S11, succes | S11 − S00 (pp) |",
        "|---:|---:|---:|---:|",
    ]
    n5 = summary["cells"]["5"]
    for seed, delta in zip(map(str, SEEDS), deltas, strict=True):
        lines.append(
            f"| {seed} | {percent(n5['S00']['success']['by_seed'][seed])} | "
            f"{percent(n5['S11']['success']['by_seed'][seed])} | {delta} |"
        )
    lines += [
        "",
        "Intervalul folosește percentilele 2,5 și 97,5 din 10.000 de medii ale câte cinci diferențe "
        "reeșantionate cu înlocuire (`default_rng(0)`). Este condiționat de lotul comun de scenarii "
        "și cuantifică variația între semințele de antrenare.",
    ]
    if not any(primary["by_seed"].values()):
        lines.append("Toate cele cinci diferențe observate sunt zero, deci și intervalul bootstrap se reduce la zero.")
    lines += [
        "",
        "## Rezultate la endpoint",
        "",
        "Ratele celulelor sunt medii ale celor cinci semințe, cu 50 de episoade per sămânță și grup. "
        "Coliziunile, deadlock-ul și timeout-ul sunt indicatorii de episod returnați de evaluator. "
        "Timpul normalizat este raportul față de expert în episoadele cu succes pereche, mediat "
        "pe semințele cu valori disponibile. Valorile individuale pe sămânță se află în `summary.json`.",
    ]
    for n in GROUPS:
        lines += [
            "", f"### N = {n}", "",
            "| Celulă | Dataset | Mască | Succes | Coliziuni | Deadlock | Timeout | Timp normalizat |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for cell, (dataset, mask) in CELLS.items():
            row = summary["cells"][n][cell]
            rates = " | ".join(percent(row[key]["mean"]) for key in OUTCOMES[:-1])
            lines.append(f"| {cell} | {dataset.upper()} | `{list(mask)}` | {rates} | "
                         f"{format_number(row['normalized_time']['mean'], 3)} |")
        expert = summary["expert"]["by_n"][n]
        rates = " | ".join(percent(expert[key]) for key in OUTCOMES[:-1])
        lines.append(f"| Expert | — | — | {rates} | {format_number(expert['normalized_time'], 3)} |")
        lines += [
            "",
            "| Efect pereche | Succes (pp) | Coliziuni (pp) | Deadlock (pp) | Timeout (pp) | Timp normalizat |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, metrics in summary["factorial_effects"][n].items():
            values = [metrics[f"{key}_pp"]["mean"] for key in OUTCOMES[:-1]]
            rendered = " | ".join(format_number(value, signed=True) for value in values)
            time = format_number(metrics["normalized_time"]["mean"], 3, signed=True)
            lines.append(f"| `{label.replace('-', '−')}` | {rendered} | {time} |")
    lines += [
        "",
        "## Diagnostice de mișcare",
        "",
        "Prima pornire se măsoară de la `start_delay`. Prima repornire se măsoară după o oprire "
        "legitimă la Z1 sau în urma liderului, de la prima oportunitate cu viteza cerută de expert "
        "de cel puțin 0,02 m/s. Evenimentul măsurat este prima comandă aplicată pozitivă, "
        "`u_app.v > 0`. Fracțiile la ≤ 1 s includ toți eligibilii în numitor, inclusiv agenții "
        "blocați până la final. Agregăm numărătorii și numitorii peste cele cinci semințe per celulă. "
        "Pentru expert, numărătorii provin dintr-o singură evaluare a lotului.",
        "",
        "Vitezele sunt medii în m/s. Fiecare triplet urmează ordinea `v_cmd` / `u_app.v` / `v_act`. "
        "La oportunitate intră un eșantion per agent eligibil. Pe fereastra disponibilă, fiecare tick "
        "înregistrat de la oportunitate contribuie o dată. Numărul de eșantioane și extremele "
        "fiecărei viteze sunt în `summary.json`.",
    ]
    for key, title in MOTION.items():
        lines += [
            "", f"### {title}", "",
            "| N | Celulă | Ineligibili | Eligibili | ≤ 1 s | Blocați la final | "
            "Viteze la oportunitate | Viteze pe fereastră |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for n in GROUPS:
            rows = {cell: summary["cells"][n][cell]["diagnostics"][key] for cell in CELLS}
            rows["Expert"] = summary["expert"]["diagnostics"]["by_n"][n][key]
            for cell, row in rows.items():
                speeds = [
                    " / ".join(format_number(row[window][speed]["mean"], 3) for speed in SPEEDS)
                    if row["eligible"] else "neevaluabilă"
                    for window in ("at_opportunity", "available_window")
                ]
                lines.append(
                    f"| {n} | {cell} | {row['ineligible']} | {row['eligible']} | "
                    f"{percent(row['fraction_within_1s'])} | {row['blocked_at_end']} | "
                    f"{speeds[0]} | {speeds[1]} |"
                )
    starts = [n5[cell]["diagnostics"]["first_start"] for cell in ("S10", "S11")]
    restarts = [n5[cell]["diagnostics"]["first_restart"] for cell in ("S10", "S11")]
    collisions = [percent(n5[cell]["collisions"]["mean"]) for cell in ("S10", "S11")]
    deadlocks = [percent(n5[cell]["deadlock"]["mean"]) for cell in ("S10", "S11")]
    lines += [
        "",
        f"La N = 5, S10 și S11 au rămas cu {starts[0]['blocked_at_end']}/{starts[0]['eligible']} "
        f"și {starts[1]['blocked_at_end']}/{starts[1]['eligible']} agenți blocați la prima pornire. "
        f"La prima repornire, numărul a fost {restarts[0]['blocked_at_end']}/{restarts[0]['eligible']} "
        f"și {restarts[1]['blocked_at_end']}/{restarts[1]['eligible']}, dintre agenții cu oportunitate. "
        "Eligibilitatea pentru repornire depinde de traiectoria fiecărei politici, iar ratele "
        "descriu subgrupurile observate.",
        "",
        f"În același grup, fracția pornirilor în ≤ 1 s este {percent(starts[0]['fraction_within_1s'])} "
        f"pentru S10 și {percent(starts[1]['fraction_within_1s'])} pentru S11. "
        f"Ratele de deadlock sunt {deadlocks[0]} și {deadlocks[1]}, iar ratele de coliziune sunt "
        f"{collisions[0]} și {collisions[1]}, în aceeași ordine. Un episod poate avea atât o coliziune, "
        "cât și un deadlock.",
        "",
        "## Decizia pentru S2-05",
        "",
    ]
    if all(n5[cell]["success"]["mean"] < .05 for cell in ("S10", "S11")):
        lines += ["Ambele brațe D1 au rămas sub 5% succes la N = 5.", ""]
    lines += [
        f"La N = 5, câștigul mediu pereche S11 − S10 este **{format_number(gain, signed=True)} pp** "
        f"({relation} 5,0 pp după rotunjirea preregistrată la 10 zecimale). Aplicarea regulii G-D1 "
        f"selectează **{arm}**, `selected_d1_masked_obs_indices = {selected}`. "
        "Cele cinci directoare de rulare ale brațului selectat păstrează cele zece "
        "checkpoint-uri originale pentru reutilizare în S2-05.",
        "",
    ]
    return "\n".join(lines)


def plot_comparison(summary: dict, staging: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(RUNS / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({
        "font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#64748b", "text.color": "#142235",
        "axes.labelcolor": "#334155", "xtick.color": "#334155", "ytick.color": "#334155",
        "pdf.fonttype": 42,
    })
    figure, axes = plt.subplots(2, 3, figsize=(12.1, 7.4), sharey=True)
    figure.subplots_adjust(left=.085, right=.972, top=.819, bottom=.181, wspace=.23, hspace=.47)
    labels = [f"{cell}\n{dataset.upper()} {'[3]' if mask else '∅'}"
              for cell, (dataset, mask) in CELLS.items()]
    positions = np.arange(len(CELLS))
    for row, n in enumerate(GROUPS):
        success, failures, motion = axes[row]
        cells = list(summary["cells"][n].values())
        for axis in axes[row]:
            axis.set_xticks(positions, labels)
            axis.set_ylim(0, 1.07)
            axis.set_yticks(np.linspace(0, 1, 5))
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.grid(axis="y", alpha=.17)
            axis.set_axisbelow(True)
            axis.tick_params(axis="x", length=0, pad=6)
        success.set_ylabel(f"N = {n}\nFracție", fontweight="bold")
        success.set_title("Succes", loc="left", fontweight="bold")
        successes = [cell["success"]["mean"] for cell in cells]
        success.bar(positions, successes, width=.57, color="#236789", label="Media celor 5 semințe")
        success.axhline(summary["expert"]["by_n"][n]["success"], color="#152935", linestyle="--",
                        linewidth=1.2, label="Expert")
        for index, (cell, mean) in enumerate(zip(cells, successes, strict=True)):
            seeds = list(cell["success"]["by_seed"].values())
            success.scatter(index + np.linspace(-.20, .20, len(seeds)), seeds, s=12, color="#142235",
                            edgecolor="white", linewidth=.35, zorder=3, clip_on=False)
            success.annotate(percent(mean), (index, max(seeds)), xytext=(0, 5),
                             textcoords="offset points", ha="center", va="bottom", fontsize=8)

        failures.set_title("Eșecuri de episod", loc="left", fontweight="bold")
        failures.bar(positions - .16, [cell["deadlock"]["mean"] for cell in cells], width=.30,
                     color="#9b3b32", label="Deadlock")
        failures.bar(positions + .16, [cell["collisions"]["mean"] for cell in cells], width=.30,
                     color="#d29b33", label="Coliziuni")

        motion.set_title("Comandă aplicată > 0 în ≤ 1 s", loc="left", fontweight="bold")
        for key, offset, color in zip(MOTION, (-.16, .16), ("#286f65", "#7954a1"), strict=True):
            diagnostics = [cell["diagnostics"][key] for cell in cells]
            fractions = [item["fraction_within_1s"] for item in diagnostics]
            motion.bar(positions + offset, [value or 0 for value in fractions], width=.30,
                       color=color, label=MOTION[key])
            if key == "first_restart":
                for index, item in enumerate(diagnostics):
                    count = item["eligible"]
                    label = f"n={count}" if count else "n/e"
                    motion.annotate(label, (index + offset, fractions[index] or 0), xytext=(0, 3),
                                    textcoords="offset points", ha="center", va="bottom", fontsize=7, color=color)
        if row == 0:
            for axis in axes[row]:
                handles, labels_legend = axis.get_legend_handles_labels()
                if axis is success:
                    handles, labels_legend = handles[::-1], labels_legend[::-1]
                axis.legend(handles, labels_legend, loc="lower left", bbox_to_anchor=(0, 1.10),
                            ncol=2, frameon=False, handlelength=1.35, columnspacing=.9, borderaxespad=0,
                            fontsize=8.5)

    primary = summary["primary_contrast"]
    low, high = map(format_number, primary["ci95"])
    figure.text(.085, .965, "CCR-04 · Factorial Uniform la 3.597 actualizări",
                fontsize=19, fontweight="bold", va="top")
    figure.text(.085, .923, "5 semințe per celulă · 50 de scenarii comune per grup",
                fontsize=10.5, color="#334155", va="top")
    figure.text(.085, .083, f"Contrast primar N = 5: S11 − S00 = "
                f"{format_number(primary['mean_pp'], signed=True)} pp "
                f"(IC 95% bootstrap pereche [{low}; {high}] pp).", fontweight="bold")
    figure.text(.085, .052, "Punctele arată semințele individuale. n este numărul eligibililor pentru repornire. "
                "n/e = neevaluabilă.", fontsize=9, color="#334155")
    figure.savefig(staging / "comparison_2x2.png", dpi=300)
    figure.savefig(staging / "comparison_2x2.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def publish(summary: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publish-", dir=RUNS) as directory:
        staging = Path(directory)
        plot_comparison(summary, staging)
        (staging / "report.md").write_text(report_text(summary), encoding="utf-8")
        for filename in ("report.md", "comparison_2x2.png", "comparison_2x2.pdf"):
            (staging / filename).replace(RESULTS / filename)
        write_json(RESULTS / "summary.json", summary)
    print(f"Rezultate publicate în {RESULTS.relative_to(THESIS)}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers trebuie să fie pozitiv")
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Runner-ul CCR-04 este deja activ.\n")
        publish(run(args.workers))


if __name__ == "__main__":
    main()
