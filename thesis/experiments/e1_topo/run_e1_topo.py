"""Run the official CCR08-04 policy matrix on its clean execution commit."""

import argparse
from fnmatch import fnmatchcase
from itertools import product
import json
from multiprocessing import get_context
import os
from tempfile import NamedTemporaryFile
from time import monotonic

from experiments.e1_topo.plan_e1_topo import DATA, RUNS, require_clean
from experiments.e2_topo.run_e2_topo import _frozen_lots, _init_worker
from ml.eval.e1_topo_rollout import Checkpoint, evaluate_scenario, load_policy
from ml.eval.topo_rollout import MASK
from ml.models.policy import OBS_TRANSFORM_VERSION
from sim2d.scenario import sample_scenario
from tools.dod import (
    CCR07_BENCHMARK, CCR07_MODES, CCR07_REGIMES, CCR08_EVAL_CELLS, REPO,
    _ccr07_audit_physical_outcome, _ccr07_safe_path, _ccr08_deadline,
    _ccr08_evaluation_blocks, _ccr08_experts, _ccr08_json, _ccr08_metrics,
    _ccr08_short_metrics, audit_ccr08_training, changed_files, check_ccr08_prereg, git,
)


BASE = "bbf4385779eff208888f2682730b4ead276c560f"
EVALUATIONS = RUNS / "evaluations.json"
SOURCE_PATHS = ("thesis/experiments/e1_topo/*.py", "thesis/ml/eval/*e1_topo*.py", "thesis/tests/**/*e1_topo*.py")


def execution_commit() -> str:
    """Require clean execution directly on the requested ticket base."""
    head = git("rev-parse", "HEAD").decode().strip()
    require_clean(head)
    if git("rev-list", "--parents", "-n", "1", head).decode().split() != [head, BASE]:
        raise ValueError("CCR08-04 requires an execution commit directly on the frozen ticket base")
    for path in changed_files(head, BASE):
        if not any(fnmatchcase(path, pattern) for pattern in SOURCE_PATHS):
            raise ValueError(f"Unexpected execution commit path: {path}")
    return head


def frozen_scenarios(lots: dict) -> dict:
    """Load stored topology scenarios and sample each frozen WORLD-1 ID in order."""
    scenarios, _ = _frozen_lots(lots, _ccr08_json(REPO, CCR07_BENCHMARK))
    for topology, n in CCR08_EVAL_CELLS:
        if topology == "topo_4way":
            scenarios[topology, n] = [sample_scenario(seed, n) for seed in lots[topology, n]]
    if scenarios.keys() != lots.keys() or any(
        [scenario.episode_seed for scenario in scenarios[key]] != seeds
        or any(len(scenario.agents) != key[1] for scenario in scenarios[key])
        for key, seeds in lots.items()
    ):
        raise ValueError("Frozen scenario inventory or order differs from the preregistered lots")
    return scenarios


def matrix_keys(length: int, updates: int) -> tuple:
    """Return the canonical policy block keys, with N=10 at U only."""
    return tuple((topology, n, update, mode, regime, seed)
                 for (topology, n), update, mode, regime, seed in product(
                     CCR08_EVAL_CELLS, (length, updates), CCR07_MODES, CCR07_REGIMES, range(5))
                 if n != 10 or update == updates)


def _checkpoint_sources(digests: dict) -> dict:
    training = _ccr08_json(RUNS, "training.json")
    rows = {(row["regime"], row["seed"]): row for row in training["runs"]}
    return {key: Checkpoint(*key, _ccr07_safe_path(RUNS, rows[key[:2]]["checkpoints"][str(key[2])]["path"]), digest)
            for key, digest in digests.items()}


def _replay(job: tuple) -> dict:
    scenario, mode, checkpoint, norm_digest = job
    policy = load_policy(checkpoint, DATA / "norm.json", norm_digest)
    row = evaluate_scenario(scenario, mode, policy)
    deadline = _ccr08_deadline(row["topology"], row["n_agents"])
    if row["deadline_s"] != deadline:
        raise ValueError(f"Invalid primary deadline for scenario {row['seed']}")
    _ccr07_audit_physical_outcome(row, deadline)
    if row["topology"] == "topo_5way":
        short = row["short_deadline"]
        limit = 30 + 9 * row["n_agents"]
        _ccr07_audit_physical_outcome(short, limit)
        completed = row["physical_success"] and row["finish_time"] <= limit
        if (short["deadline_s"] != limit or short["physical_success"] is not completed
                or (completed and short["finish_time"] != row["finish_time"])):
            raise ValueError(f"Invalid short-deadline snapshot for scenario {row['seed']}")
    return row


def _summarize_rows(rows: list, experts: list, topology: str, mode: str) -> dict:
    if [row["seed"] for row in rows] != [row["seed"] for row in experts]:
        raise ValueError("Policy and frozen expert scenario order differs")
    output = dict(metrics=_ccr08_metrics(rows, experts, mode))
    if topology == "topo_5way":
        output["short_deadline_metrics"] = _ccr08_short_metrics(rows)
    return output


def pooled_metrics(evaluations: list, experts: dict) -> list:
    """Pool episode outcomes and completion pairs over the five training seeds."""
    blocks = {(b["topology"], b["n_agents"], b["update"], b["mode"], b["regime"], b["policy_seed"]): b["episodes"]
              for b in evaluations}
    pooled = []
    for topology, n, update, mode, regime in dict.fromkeys(key[:-1] for key in blocks):
        rows = [row for seed in range(5) for row in blocks[topology, n, update, mode, regime, seed]]
        pooled.append(dict(topology=topology, n_agents=n, update=update, mode=mode, regime=regime,
                           **_summarize_rows(rows, experts[topology, n] * 5, topology, mode)))
    return pooled


def _evaluate(pool, keys: tuple, scenarios: dict, experts: dict, checkpoints: dict, norm_digest: str) -> list:
    jobs = ((scenario, mode, checkpoints[regime, seed, update], norm_digest)
            for topology, n, update, mode, regime, seed in keys for scenario in scenarios[topology, n])
    results = pool.imap(_replay, jobs, chunksize=2)
    blocks = []
    episode_count = 0
    for topology, n, update, mode, regime, seed in keys:
        rows = [next(results) for _ in scenarios[topology, n]]
        if any((row["topology"], row["n_agents"]) != (topology, n) for row in rows):
            raise ValueError(f"Scenario cell differs for {topology}, N={n}")
        blocks.append(dict(
            topology=topology, n_agents=n, update=update, mode=mode, regime=regime, policy_seed=seed,
            checkpoint_sha256=checkpoints[regime, seed, update].sha256, norm_sha256=norm_digest,
            masked_obs_indices=list(MASK), obs_transform_version=OBS_TRANSFORM_VERSION,
            eval_mode=True, gradients_enabled=False, training_updates=0, dart_noise=0,
            readmission_attempts=0, exclusions=0, reordered=0, episodes=rows,
            **_summarize_rows(rows, experts[topology, n], topology, mode),
        ))
        episode_count += len(rows)
        if len(blocks) % 10 == 0:
            print(f"Policy evaluation progress: {len(blocks)}/390 blocks, {episode_count:,}/20,400 episodes", flush=True)
    return blocks


def _publish(run: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=RUNS, delete=False) as stream:
        temporary = stream.name
    try:
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump(run, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.link(temporary, EVALUATIONS)
    finally:
        os.unlink(temporary)


def run_official(workers: int) -> None:
    if workers < 1:
        raise ValueError("Workers must be positive")
    started = monotonic()
    head = execution_commit()
    if EVALUATIONS.exists() or EVALUATIONS.is_symlink():
        raise FileExistsError(f"Official evaluations already exist: {EVALUATIONS}")
    print(f"Verifying G8 on execution commit {head}", flush=True)
    length, updates, digests, norm_digest = audit_ccr08_training()
    provenance, lots = check_ccr08_prereg(require_empty=False)
    if provenance["execution_commit"] != head:
        raise ValueError("Execution commit changed during preflight")
    scenarios = frozen_scenarios(lots)
    experts = _ccr08_experts(lots)
    checkpoints = _checkpoint_sources(digests)
    keys = matrix_keys(length, updates)
    if len(keys) != 390 or sum(len(scenarios[key[:2]]) for key in keys) != 20_400:
        raise ValueError("Invalid evaluation matrix size")
    print(f"Evaluating 390 policy blocks and 20,400 episodes with {workers} CPU workers", flush=True)
    rollout_started = monotonic()
    with get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        evaluations = _evaluate(pool, keys, scenarios, experts, checkpoints, norm_digest)
    rollout_seconds = monotonic() - rollout_started
    execution_commit()
    check_ccr08_prereg(require_empty=False, run=provenance)
    pooled = pooled_metrics(evaluations, experts)
    _ccr08_evaluation_blocks(dict(evaluations=evaluations, pooled=pooled), lots, digests, norm_digest, updates)
    wall_seconds = monotonic() - started
    _publish(dict(provenance=provenance, evaluations=evaluations, L=length, U=updates, workers=workers,
                  torch_threads_per_worker=1, rollout_seconds=rollout_seconds, wall_seconds=wall_seconds))
    print(f"Published 390 policy blocks and 20,400 episodes in {monotonic() - started:.2f} seconds", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run_official(args.workers)


if __name__ == "__main__":
    main()
