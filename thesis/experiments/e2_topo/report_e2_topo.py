"""Publish the English CCR-07 report from frozen evaluations and references."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from shutil import rmtree

import numpy as np

from experiments.e1_curriculum.report_e1_v2 import metrics as e1_metrics
from experiments.e2_topo.topo_report_render import write_publication
from ml.eval.topo_rollout import EXPERT, PASSTHROUGH, SHIELDED, UPDATE, episode_metrics, primary_deadline
from tools.dod import (
    CCR07_BASES, CCR07_BENCHMARK, CCR07_FILE_LOCKS, CCR07_MODES, CCR07_REGIMES, CCR07_RUN, CCR07_VERDICTS, REPO,
    _ccr07_audit_physical_outcome, _ccr07_safe_path, audit_ccr07_e0, audit_ccr07_metrics, check_ccr07_prereg, git,
)

E0_SUMMARY = "thesis/results/e0_topo/summary.json"
OUTPUT = "thesis/results/e2_topo"
E1_REFERENCE = "results/e1_v2/summary.json"
C3_REFERENCE = "results/c3_shield_sim2d/summary.json"
UNAVAILABLE_REFERENCE = "N/A — no frozen reference"
SEEDS = range(5)


def _validate(run: dict, e0: dict) -> dict:
    audit_ccr07_e0(e0)
    e0_provenance, _ = check_ccr07_prereg(require_empty=False, run=e0["provenance"])
    blocks = run["evaluations"]
    provenance, _ = check_ccr07_prereg(require_empty=False, run=run["provenance"], evaluations=blocks)
    audit_ccr07_metrics(blocks)
    benchmark_bytes = _ccr07_safe_path(REPO, CCR07_BENCHMARK).read_bytes()
    if sha256(benchmark_bytes).hexdigest() != provenance["benchmark_sha256"]:
        raise ValueError("The frozen benchmark bytes changed during the audit")
    benchmark = json.loads(benchmark_bytes)
    if benchmark["provenance"] != {key: value for key, value in e0_provenance.items() if key != "benchmark_sha256"}:
        raise ValueError("The benchmark provenance differs from the E0 gate")
    lots = {(lot["topology"], lot["n_agents"]): lot for lot in benchmark["lots"]}
    for block in blocks:
        key = block["topology"], block["n_agents"]
        rows = block["episodes"]
        deadline = primary_deadline(*key)
        for row in rows:
            if row["deadline_s"] != deadline:
                raise ValueError(f"Unexpected primary deadline for {key}")
            _ccr07_audit_physical_outcome(row, deadline)
        if block["regime"] == EXPERT:
            for row, frozen in zip(rows, lots[key]["episodes"], strict=True):
                if row["admissibility_violation"] or any(row[field] != value for field, value in frozen.items()):
                    raise ValueError(f"Expert episode differs from the frozen benchmark for {key}, seed {row['seed']}")
            if block["metrics"] != episode_metrics(rows, rows):
                raise ValueError(f"Expert metrics differ from the episode records for {key}")
    return benchmark


def _frozen_four_way() -> tuple[list[dict], dict]:
    references, hashes = {}, {}
    for name in (E1_REFERENCE, C3_REFERENCE):
        path = f"thesis/{name}"
        data = _ccr07_safe_path(REPO, path).read_bytes()
        hashes[name] = sha256(data).hexdigest()
        if hashes[name] != CCR07_FILE_LOCKS[path]:
            raise ValueError(f"Frozen reference SHA-256 mismatch for {name}")
        references[name] = json.loads(data)["evaluations"]
    expert, = [block for block in references[E1_REFERENCE]
               if (block["regime"], block["split"]) == (EXPERT, "rollout_eval")]
    by_scenario = {(row["n_agents"], row["seed"]): row for row in expert["episodes"]}
    four_way = []
    for n, mode, regime in product((2, 5), CCR07_MODES, CCR07_REGIMES):
        if mode == PASSTHROUGH:
            pairs = [(row, by_scenario[n, row["seed"]]) for block in references[E1_REFERENCE]
                     if (block["regime"], block["update"], block["split"]) == (regime, UPDATE, "rollout_eval")
                     for row in block["episodes"] if row["n_agents"] == n]
            metrics = e1_metrics(pairs)
            metrics.update(veto_tick_rate=0.0, veto_episode_rate=0.0)
        elif n == 5:
            frozen, = [block for block in references[C3_REFERENCE]
                       if (block["split"], block["n_agents"], block["mode"], block["regime"])
                       == ("rollout_eval", n, mode, regime)]
            metrics = frozen["aggregate"]
        else:
            metrics = {"physical_success": UNAVAILABLE_REFERENCE}
        four_way.append(dict(topology="4-way", n_agents=n, mode=mode, regime=regime, **metrics))
    return four_way, hashes


def _paired_contrasts(success_counts: dict) -> list[dict]:
    contrasts = []
    for topology, n, mode, comparison in product(CCR07_BASES, (2, 5), CCR07_MODES, ("Uniform", "Anti")):
        deltas = np.asarray([
            100 * (success_counts[topology, n, mode, "Curriculum", seed]
                   - success_counts[topology, n, mode, comparison, seed]) / 50
            for seed in SEEDS
        ], dtype=np.float64)
        draws = np.random.default_rng(0).integers(0, 5, size=(10_000, 5))
        lo, hi = np.percentile(deltas[draws].mean(axis=1), [2.5, 97.5], method="linear")
        verdict = "Curriculum advantage" if lo > 0 else "Curriculum disadvantage" if hi < 0 else "Inconclusive"
        contrasts.append(dict(
            topology=topology, n_agents=n, mode=mode, comparison=comparison, seed_order=list(SEEDS),
            by_seed_pp=deltas.tolist(), mean_pp=float(deltas.mean()), ci95_pp=[float(lo), float(hi)], verdict=verdict,
        ))
    return contrasts


def _retraining_verdict(counts: dict, methodology: str) -> str:
    passing = all(
        row["episodes"] == 250
        and row["physical_success"] >= 200
        and row["physical_success"] >= 223
        and row["wall_or_simultaneous"] <= 5
        and row["robot_robot_or_simultaneous"] <= 5
        for row in counts.values()
    )
    return CCR07_VERDICTS[0] if passing and methodology == "PASS" else CCR07_VERDICTS[1]


def make_summary(run: dict, e0: dict) -> dict:
    """Audit the original blocks and derive pooled metrics, contrasts, and the binding decision."""
    benchmark = _validate(run, e0)
    four_way, reference_sha256 = _frozen_four_way()
    blocks = run["evaluations"]
    policies = {(b["topology"], b["n_agents"], b["mode"], b["regime"], b["policy_seed"]): b["episodes"]
                for b in blocks if b["regime"] != EXPERT}
    experts = {(b["topology"], b["n_agents"]): b["episodes"] for b in blocks if b["regime"] == EXPERT}
    pooled, counts = [], {}
    for topology, n, mode, regime in product(CCR07_BASES, (2, 5), CCR07_MODES, CCR07_REGIMES):
        rows = [row for seed in SEEDS for row in policies[topology, n, mode, regime, seed]]
        metrics = episode_metrics(rows, experts[topology, n] * len(SEEDS))
        pooled.append(dict(topology=topology, n_agents=n, mode=mode, regime=regime, **metrics))
        if (n, mode, regime) == (5, SHIELDED, "Curriculum"):
            counts[topology] = dict(
                episodes=len(rows), physical_success=sum(row["physical_success"] for row in rows),
                wall_or_simultaneous=sum(row["first_contact"] in ("wall", "simultaneous") for row in rows),
                robot_robot_or_simultaneous=sum(row["first_contact"] in ("robot_robot", "simultaneous") for row in rows),
            )
    success_counts = {key: sum(row["physical_success"] for row in rows) for key, rows in policies.items()}
    methodology = "PASS"
    admission_fields = ("topology", "n_agents", "primary_deadline_s", "n_admitted", "n_rejected",
                        "physical_success", "collisions", "deadlock", "timeout", "rejection_rate")
    return dict(
        provenance=run["provenance"], evaluations=blocks, reference_sha256=reference_sha256, four_way=four_way,
        ood_pooled=pooled, contrasts=_paired_contrasts(success_counts), retraining_counts=counts,
        methodological_status=methodology, verdict=_retraining_verdict(counts, methodology),
        expert_admission={
            name: [{field: cell[field] for field in admission_fields} for cell in cells]
            for name, cells in (("independent_e0", e0["cells"]), ("benchmark", benchmark["lots"]))
        },
    )


def generate() -> Path:
    """Generate an official report once from a clean CCR-07 branch."""
    if git("branch", "--show-current").decode().strip() != "c3/ccr07-topo" or git("status", "--porcelain"):
        raise ValueError("Official publication requires a clean c3/ccr07-topo checkout")
    run = json.loads(_ccr07_safe_path(REPO, CCR07_RUN).read_bytes())
    e0_bytes = _ccr07_safe_path(REPO, E0_SUMMARY).read_bytes()
    if git("show", f"HEAD:{E0_SUMMARY}") != e0_bytes:
        raise ValueError("The E0 gate differs from its committed summary")
    summary = make_summary(run, json.loads(e0_bytes))
    output = _ccr07_safe_path(REPO, OUTPUT)
    output.mkdir()
    try:
        write_publication(output, summary)
    except BaseException:
        rmtree(output)
        raise
    return output


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(f"Published the audited report, summary, and figures in {generate().relative_to(REPO)}.")


if __name__ == "__main__":
    main()
