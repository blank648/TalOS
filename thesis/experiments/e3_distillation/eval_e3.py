"""Run CCR06-04 with python -B -m experiments.e3_distillation.eval_e3."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from experiments.e1_curriculum.eval_shield_sim2d import _read, _reference_episodes
from ml.dataset.schema import file_sha256
from ml.eval.e3_rollout import (
    LOT_SIZES, MODELS, MODES, POLICY_SEEDS, UPDATE, Checkpoint, Lots, evaluate_lot, init_worker,
    verify_bc_checkpoint,
)
from ml.models.e3_inputs import E3_MASK, load_privileged_norm
from ml.models.policy import Normalization, load_norm
from tools.dod import THESIS, check_ccr06_prereg, git

from .report_e3 import block_metrics, make_summary, render_report, verify_bc_block, verify_ids
from .train_e3 import PRIVILEGED_DIGEST


BC_RUNS = THESIS / "runs/e1_v2"
E3_RUNS = THESIS / "runs/e3"
OUTPUT = THESIS / "results/e3"


def _require_clean_branch() -> None:
    if (git("branch", "--show-current").decode().strip() != "c3/ccr06-e3"
            or git("status", "--porcelain")):
        raise ValueError("CCR06-04 requires a clean c3/ccr06-e3 worktree")


def _load_checkpoints(provenance: dict, norm: Normalization) -> dict[tuple[str, int], Checkpoint]:
    trained = _read(E3_RUNS / "training.json")["runs"]
    rows = {(row["model"], row["seed"]): row for row in trained}
    if len(trained) != 20 or set(rows) != set(product(MODELS[1:], POLICY_SEEDS)):
        raise ValueError("Expected the 20 CCR06-03 checkpoint receipts")
    training_run = trained[0]["provenance"]
    check_ccr06_prereg(require_empty=False, run=training_run)

    historical = [row for row in _read(BC_RUNS / "training.json")["runs"] if row["regime"] == "Uniform"]
    uniform = {row["seed"]: row for row in historical}
    if len(historical) != 5 or set(uniform) != set(POLICY_SEEDS):
        raise ValueError("Expected the five CCR-05 Uniform checkpoint receipts")

    sources = {}
    for seed, row in uniform.items():
        if (row["U"], row["manifest_sha256"], tuple(row["masked_obs_indices"])) != (
            UPDATE, provenance["manifest_sha256"], E3_MASK,
        ):
            raise ValueError(f"Unexpected Uniform training receipt for seed {seed}")
        path = BC_RUNS / row["checkpoint_paths"][str(UPDATE)]
        verify_bc_checkpoint(path, seed, norm)
        sources["BC", seed] = Checkpoint(path, file_sha256(path), row)

    for (model, seed), row in rows.items():
        metadata = (
            row["update"], row["U"], row["manifest_sha256"], row["norm_sha256"],
            tuple(row["masked_obs_indices"]), row["provenance"], row["regime"],
        )
        if metadata != (UPDATE, UPDATE, provenance["manifest_sha256"], provenance["norm_sha256"],
                        E3_MASK, training_run, "Uniform"):
            raise ValueError(f"Unexpected E3 checkpoint receipt for {model}, seed {seed}")
        path = E3_RUNS / row["checkpoint"]
        digest = file_sha256(path)
        if digest != row["checkpoint_sha256"]:
            raise ValueError(f"{path}: checkpoint SHA-256 differs from CCR06-03")
        if model == "T1a" and row["norm_privileged_sha256"] != PRIVILEGED_DIGEST:
            raise ValueError(f"{path}: privileged normalization differs from CCR06-03")
        sources[model, seed] = Checkpoint(path, digest, row)
    return sources


def _load_references(provenance: dict, lots: Lots) -> tuple[dict, dict, dict]:
    ccr05 = _read(THESIS / "results/e1_v2/summary.json")
    c3 = _read(THESIS / "results/c3_shield_sim2d/summary.json")
    if any(provenance["scenarios_sha256"] != reference["provenance"]["scenarios_sha256"]
           for reference in (ccr05, c3)):
        raise ValueError("Scenario provenance differs from historical references")

    experts, historical, shielded = {}, {}, {}
    for lot, ids in lots.items():
        seeds = [seed for _, seed in ids]
        experts[lot] = _reference_episodes(ccr05, *lot, seeds, "expert", None, None)
        verify_ids(experts[lot], ids)
        for seed in POLICY_SEEDS:
            historical[lot, seed] = _reference_episodes(ccr05, *lot, seeds, "Uniform", seed, UPDATE)
        if lot[1] in (5, 10):
            for mode in MODES:
                block, = [row for row in c3["evaluations"]
                          if (row["split"], row["n_agents"], row["regime"], row["mode"])
                          == (*lot, "Uniform", mode)]
                for seed in POLICY_SEEDS:
                    episodes = block["by_seed"][str(seed)]["episodes"]
                    verify_ids(episodes, ids)
                    shielded[lot, seed, mode] = episodes
    return experts, historical, shielded


def evaluate_matrix(lots: Lots, provenance: dict, workers: int) -> tuple[dict, dict]:
    if {lot: len(ids) for lot, ids in lots.items()} != LOT_SIZES:
        raise ValueError("Unexpected preregistered lot matrix")
    norm = load_norm(THESIS / "data/d2/norm.json")
    privileged = load_privileged_norm(E3_RUNS / "norm_privileged.json", PRIVILEGED_DIGEST)
    check_ccr06_prereg(require_empty=False, run=privileged["provenance"])
    checkpoints = _load_checkpoints(provenance, norm)
    experts, ccr05, c3 = _load_references(provenance, lots)
    blocks = []
    completed = 0

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=init_worker,
                             initargs=(checkpoints, norm, privileged)) as pool:
        for model, seed, mode, (lot, scenario_ids) in product(MODELS, POLICY_SEEDS, MODES, lots.items()):
            split, n_agents = lot
            episodes = evaluate_lot(scenario_ids, model=model, seed=seed, mode=mode, executor=pool)
            verify_ids(episodes, scenario_ids)
            block = dict(
                model=model, policy_seed=seed, mode=mode, split=split, n_agents=n_agents, update=UPDATE,
                checkpoint_sha256=checkpoints[model, seed].sha256, episodes=episodes,
                metrics=block_metrics(episodes, experts[lot], mode),
            )
            verify_bc_block(block, ccr05, c3)
            blocks.append(block)
            completed += len(episodes)
            print(f"{len(blocks):3d}/150 · {completed:4d}/9000 · {model} s={seed} {mode} N={n_agents}", flush=True)

    _require_clean_branch()
    current, _ = check_ccr06_prereg(require_empty=False, run=provenance, evaluations=blocks)
    summary = make_summary(
        provenance, blocks, expected_provenance=current, lots=lots, experts=experts, ccr05=ccr05, c3=c3,
        checkpoint_hashes={key: checkpoint.sha256 for key, checkpoint in checkpoints.items()},
    )
    return summary, experts


def run_official(workers: int) -> Path:
    if workers < 2:
        raise ValueError("CCR06-04 requires at least two CPU workers")
    _require_clean_branch()
    provenance, lots = check_ccr06_prereg(require_empty=False)
    started = monotonic()
    summary, experts = evaluate_matrix(lots, provenance, workers)
    payload = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    report = render_report(summary, lots, experts)
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".e3-", dir=OUTPUT) as temp:
        files = {"summary.json": payload, "report.md": report}
        for name, content in files.items():
            (Path(temp) / name).write_text(content, encoding="utf-8")
        for name in files:
            (Path(temp) / name).replace(OUTPUT / name)
    print(f"150 blocks, 9000 episodes, BC parity 900/900 + 1300/1300; {monotonic() - started:.2f} s",
          flush=True)
    return OUTPUT / "summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(2, min(8, os.cpu_count() or 2)))
    args = parser.parse_args()
    if args.workers < 2:
        parser.error("--workers must be at least 2")
    run_official(args.workers)


if __name__ == "__main__":
    main()
