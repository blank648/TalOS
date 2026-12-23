"""Replay the official CCR-07 benchmark with the frozen E1-v2 checkpoints."""

import argparse
from hashlib import sha256
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import torch

from ml.eval.topo_rollout import Checkpoint, EXPERT, MASK, UPDATE, episode_metrics, evaluate_scenario, load_frozen_policy
from ml.models.policy import OBS_TRANSFORM_VERSION
from sim2d.topo_scenarios import TopologyAgent, TopologyScenario
from tools.dod import (
    CCR07_BENCHMARK, CCR07_CELLS, CCR07_FILE_LOCKS, CCR07_MODES, CCR07_REGIMES, CCR07_RUN, REPO,
    _ccr07_audit_physical_outcome, _ccr07_safe_path, audit_ccr07_e0, audit_ccr07_metrics, check_ccr07_prereg, git,
)

E0_SUMMARY = "thesis/results/e0_topo/summary.json"
C3_REFERENCE = "thesis/results/c3_shield_sim2d/summary.json"
D2_NORM = "thesis/data/d2/norm.json"


def _require_clean_head(execution: str) -> None:
    if (git("branch", "--show-current").decode().strip() != "c3/ccr07-topo"
            or git("rev-parse", "HEAD").decode().strip() != execution
            or git("status", "--porcelain")):
        raise ValueError("An official run requires the clean c3/ccr07-topo execution commit")


def _preflight() -> tuple[dict, dict, dict]:
    execution = git("rev-parse", "HEAD").decode().strip()
    _require_clean_head(execution)
    summary = json.loads(_ccr07_safe_path(REPO, E0_SUMMARY).read_bytes())
    audit_ccr07_e0(summary)
    provenance, ordered_ids = check_ccr07_prereg(require_empty=False)
    e0_provenance, _ = check_ccr07_prereg(require_empty=False, run=summary["provenance"])
    data = _ccr07_safe_path(REPO, CCR07_BENCHMARK).read_bytes()
    if (not ordered_ids or sha256(data).hexdigest() != provenance["benchmark_sha256"]
            or any(git("show", f"{ref}:{CCR07_BENCHMARK}") != data for ref in (execution, ""))):
        raise ValueError("The official evaluation requires the unchanged committed benchmark")
    benchmark = json.loads(data)
    if benchmark["provenance"] != {key: value for key, value in e0_provenance.items() if key != "benchmark_sha256"}:
        raise ValueError("The benchmark provenance differs from the E0 gate")
    if provenance["execution_commit"] != execution:
        raise ValueError("The execution commit changed during preflight")
    return provenance, ordered_ids, benchmark


def _frozen_lots(ordered_ids: dict, benchmark: dict) -> tuple[dict, dict]:
    scenarios, expected_experts = {}, {}
    for lot in benchmark["lots"]:
        topology, n_agents = key = lot["topology"], lot["n_agents"]
        scenarios[key] = [
            TopologyScenario(row["topology"], row["episode_seed"],
                             tuple(TopologyAgent(**agent) for agent in row["agents"]),
                             row["sigma_drift"], row["variant"])
            for row in lot["scenarios"]
        ]
        if ([scenario.episode_seed for scenario in scenarios[key]] != ordered_ids[key]
                or any(scenario.topology != topology or len(scenario.agents) != n_agents
                       for scenario in scenarios[key])):
            raise ValueError(f"Frozen scenario data differs from ordered benchmark IDs: {key}")
        expected_experts[key] = lot["episodes"]
    return scenarios, expected_experts


def _checkpoint_inventory() -> dict[tuple[str, int], Checkpoint]:
    reference = json.loads(_ccr07_safe_path(REPO, C3_REFERENCE).read_bytes())
    return {
        (row["regime"], row["policy_seed"]): Checkpoint(
            row["regime"], row["policy_seed"], _ccr07_safe_path(REPO, Path("thesis") / row["path"]), row["sha256"],
        )
        for row in reference["provenance"]["checkpoints"]
    }


def _init_worker() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def _replay(job: tuple[TopologyScenario, str, Checkpoint | None]) -> dict:
    scenario, mode, checkpoint = job
    policy = None if checkpoint is None else load_frozen_policy(
        checkpoint, _ccr07_safe_path(REPO, D2_NORM), CCR07_FILE_LOCKS[D2_NORM],
    )
    return evaluate_scenario(scenario, mode, policy)


def _evaluate(pool, lots: dict, expected_experts: dict, checkpoints: dict) -> list[dict]:
    blocks, experts = [], {}
    expert_jobs = ((scenario, EXPERT, None) for key in CCR07_CELLS for scenario in lots[key])
    results = pool.imap(_replay, expert_jobs, chunksize=2)
    for topology, n_agents in CCR07_CELLS:
        key = topology, n_agents
        rows = [next(results) for _ in lots[key]]
        for row, expected in zip(rows, expected_experts[key], strict=True):
            if row["admissibility_violation"] or any(row[field] != value for field, value in expected.items()):
                raise ValueError(f"Expert replay differs from the frozen benchmark: {key}, seed {row['seed']}")
        experts[key] = rows
        blocks.append(dict(topology=topology, n_agents=n_agents, regime=EXPERT, policy_seed=None, mode=EXPERT,
                           episodes=rows, metrics=episode_metrics(rows, rows)))
        print(f"Expert replay verified for {topology} N={n_agents}: {len(rows)} episodes", flush=True)

    cells = tuple(product(CCR07_CELLS, CCR07_REGIMES, range(5), CCR07_MODES))
    policy_jobs = ((scenario, mode, checkpoints[regime, seed])
                   for key, regime, seed, mode in cells for scenario in lots[key])
    results = pool.imap(_replay, policy_jobs, chunksize=2)
    for index, (key, regime, seed, mode) in enumerate(cells, start=1):
        topology, n_agents = key
        rows = [next(results) for _ in lots[key]]
        blocks.append(dict(
            topology=topology, n_agents=n_agents, regime=regime, policy_seed=seed, mode=mode,
            checkpoint_sha256=checkpoints[regime, seed].sha256, update=UPDATE, masked_obs_indices=list(MASK),
            obs_transform_version=OBS_TRANSFORM_VERSION, norm_sha256=CCR07_FILE_LOCKS[D2_NORM],
            eval_mode=True, training_updates=0, dart_noise=0, readmission_attempts=0,
            episodes=rows, metrics=episode_metrics(rows, experts[key]),
        ))
        if index % 5 == 0:
            print(f"Policy evaluation progress: {index}/{len(cells)} blocks ({50 * index} episodes)", flush=True)
    return blocks


def _publish(data: dict) -> None:
    path = _ccr07_safe_path(REPO, CCR07_RUN)
    serialized = json.dumps(data, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(serialized, encoding="utf-8")
        os.link(temporary, path)
    finally:
        temporary.unlink()


def run_official(workers: int) -> None:
    if workers < 1:
        raise ValueError("workers must be positive")
    started = monotonic()
    provenance, ordered_ids, benchmark = _preflight()
    output = _ccr07_safe_path(REPO, CCR07_RUN)
    if output.exists():
        raise FileExistsError(f"Official evaluations already exist: {output}")
    lots, experts = _frozen_lots(ordered_ids, benchmark)
    checkpoints = _checkpoint_inventory()
    print(f"E2-topo execution commit {provenance['execution_commit']} with {workers} CPU workers", flush=True)
    with get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        blocks = _evaluate(pool, lots, experts, checkpoints)
    _require_clean_head(provenance["execution_commit"])
    check_ccr07_prereg(require_empty=False, run=provenance, evaluations=blocks)
    audit_ccr07_metrics(blocks)
    for block in blocks:
        for row in block["episodes"]:
            _ccr07_audit_physical_outcome(row, row["deadline_s"])
    _publish(dict(provenance=provenance, evaluations=blocks))
    print(f"Published 6,000 policy and 200 expert episodes in {monotonic() - started:.2f} seconds.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    run_official(args.workers)


if __name__ == "__main__":
    main()
