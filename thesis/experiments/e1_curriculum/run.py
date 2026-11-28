"""Run the preregistered E1 baseline and resume at the last completed evaluation."""

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch
from torch import nn

from ml.curriculum.batches import BatchPlan, build_batch_plans
from ml.eval.rollout import RolloutReport, evaluate_policy, select_e1_baseline_scenarios
from ml.models.policy import Normalization, PolicyNet, load_norm, normalize_actions, normalize_obs
from ml.train_bc import REGIMES, _load_frames, train_bc


THESIS = Path(__file__).resolve().parents[2]
DATASET = THESIS / "data/d0"
RUNS = THESIS / "runs/e1_baseline"
SUMMARY = THESIS / "results/e1_baseline/summary.json"
SEEDS = (0, 1, 2)
DATASET_CONFIG_SHA256 = "d6d6cf2362935d1b97dda82fd58be5aa50498dbae447cb4a1aa8466c0f30f8ae"
PHASE1_END = 1276
TOTAL_UPDATES = 3828
CHECKPOINTS = (383, 766, 1148, 1531, 1914, 2297, 2680, 3062, 3445, 3828)
EVAL_UPDATES = tuple(sorted((*CHECKPOINTS, PHASE1_END)))
GROUPS = ("2", "5", "overall")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    # Keep partial writes under runs and publish them only after serialization.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=RUNS, delete=False) as stream:
        staging = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _metrics(report: RolloutReport) -> dict:
    return dict(overall=asdict(report.overall),
                by_n={str(n): asdict(metrics) for n, metrics in report.by_n.items()})


def _boundary_model(plan: BatchPlan, norm: Normalization, seed: int, reference: Path) -> PolicyNet:
    """Replay the MODEL-1 prefix on CPU and verify its last saved checkpoint."""
    expected = torch.load(reference, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        obs56, actions = _load_frames(plan)
        obs56 = normalize_obs(obs56, norm)
        targets = normalize_actions(actions, norm)
        batches = torch.from_numpy(plan.batches[:PHASE1_END].copy())
        torch.manual_seed(seed)
        model = PolicyNet().float()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.MSELoss()
        for update, indices in enumerate(batches, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(obs56[indices]), targets[indices])
            loss.backward()
            optimizer.step()
            if update == CHECKPOINTS[2] and (
                expected["norm"] != norm or any(
                    not torch.equal(weights, expected["model_state_dict"][name])
                    for name, weights in model.state_dict().items()
                )
            ):
                raise ValueError(f"Boundary replay disagrees with {reference} at update {update}")
    return model


def _fit_or_resume(seed: int, regime: str, plan: BatchPlan, run_dir: Path) -> tuple[dict, dict[int, Path]]:
    path = run_dir / "summary.json"
    if not path.exists():
        print(f"seed={seed} {regime}: training {TOTAL_UPDATES} updates", flush=True)
        train_bc(DATASET, run_dir, seed=seed, regime=regime)
    trained = _read_json(path)
    record = dict(
        seed=seed, regime=regime, U=TOTAL_UPDATES, phase1_end_update=PHASE1_END,
        dropped_frames=413, batch_multiset_hash=plan.batch_multiset_hash,
        batch_sequence_hash=plan.batch_sequence_hash,
    )
    checkpoints = {u: run_dir / f"checkpoint_{u:06d}.pt" for u in CHECKPOINTS}
    expected = [dict(update=u, path=p.name) for u, p in checkpoints.items()]
    if any(trained.get(key) != value for key, value in record.items()) or trained["checkpoints"] != expected:
        raise ValueError(f"Training summary disagrees with the frozen plan: {path}")
    if set(run_dir.glob("*.pt")) != set(checkpoints.values()):
        raise ValueError(f"Expected exactly the 10 preregistered checkpoints in {run_dir}")
    return dict(record, run_dir=run_dir.relative_to(THESIS).as_posix(),
                checkpoints=list(CHECKPOINTS)), checkpoints


def _evaluate_run(seed, regime, plan, norm, scenarios, provenance, workers) -> dict:
    started = monotonic()
    run_dir = RUNS / f"seed_{seed}" / regime
    print(f"seed={seed} {regime}: starting run", flush=True)
    record, checkpoints = _fit_or_resume(seed, regime, plan, run_dir)
    cache_path = run_dir / "evaluation.json"
    signature = dict(
        provenance, run=record,
        checkpoint_sha256={str(u): _sha256(path) for u, path in checkpoints.items()},
    )
    cache = _read_json(cache_path) if cache_path.is_file() else dict(signature=signature, metrics={})
    if cache["signature"] != signature:
        raise ValueError(f"Evaluation inputs changed since {cache_path} was written")
    metrics = cache["metrics"]
    for update in EVAL_UPDATES:
        key = str(update)
        if key in metrics:
            continue
        print(f"seed={seed} {regime}: evaluating u={update}", flush=True)
        if update == PHASE1_END:
            model = _boundary_model(plan, norm, seed, checkpoints[CHECKPOINTS[2]])
            report = evaluate_policy(scenarios, model, norm=norm, workers=workers)
            row = dict(update=update, **_metrics(report))
        else:
            path = checkpoints[update]
            report = evaluate_policy(scenarios, path, workers=workers)
            row = dict(update=update, path=path.relative_to(THESIS).as_posix(), **_metrics(report))
            if update == TOTAL_UPDATES:
                row["failed_seeds_by_n"] = {
                    str(n): [ep.seed for ep in report.episodes if ep.n_agents == n and not ep.success]
                    for n in report.by_n
                }
        metrics[key] = row
        _write_json(cache_path, cache)

    print(f"seed={seed} {regime}: complete in {monotonic() - started:.1f}s", flush=True)
    return dict(record, checkpoint_metrics=[metrics[str(u)] for u in CHECKPOINTS],
                phase1_boundary=metrics[str(PHASE1_END)])


def _success(metrics: dict) -> dict[str, float]:
    return dict(overall=metrics["overall"]["success"],
                **{n: values["success"] for n, values in metrics["by_n"].items()})


def _spread(values: list[float]) -> dict[str, float]:
    return dict(mean=fmean(values), min=min(values), max=max(values))


def _summarize(runs: list[dict], expert: dict) -> dict:
    success = {
        (run["regime"], run["seed"], row["update"]): _success(row)
        for run in runs for row in [*run["checkpoint_metrics"], run["phase1_boundary"]]
    }
    summary = {
        regime: {
            str(u): {n: _spread([success[regime, seed, u][n] for seed in SEEDS]) for n in GROUPS}
            for u in EVAL_UPDATES
        }
        for regime in REGIMES
    }
    contrasts = {}
    for u in (PHASE1_END, TOTAL_UPDATES):
        contrasts[str(u)] = {}
        for reference in ("Uniform", "Anti"):
            contrast = {}
            for n in GROUPS:
                deltas = {
                    str(seed): 100 * (success["Curriculum", seed, u][n] - success[reference, seed, u][n])
                    for seed in SEEDS
                }
                contrast[n] = dict(_spread(list(deltas.values())), by_seed=deltas)
            contrasts[str(u)][f"Curriculum_minus_{reference}"] = contrast
    summary["paired_differences_pp"] = contrasts
    uniform_n5 = summary["Uniform"][str(TOTAL_UPDATES)]["5"]["mean"]
    expert_n5 = expert["by_n"]["5"]["success"]
    summary["uniform_final_vs_expert_n5"] = dict(
        uniform_success=uniform_n5, expert_success=expert_n5,
        ratio=uniform_n5 / expert_n5 if expert_n5 else None,
    )
    return summary


def _run(workers: int) -> None:
    started = monotonic()
    prereg = "experiments/e1_curriculum/prereg.md"
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", prereg], cwd=THESIS, check=True)
    prereg_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", prereg], cwd=THESIS, text=True,
    ).strip()
    dataset_sha = _read_json(DATASET / "manifest.json")["config_sha256"]
    if dataset_sha != DATASET_CONFIG_SHA256:
        raise ValueError("D0 config_sha256 disagrees with the preregistration")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    norm_path = DATASET / "norm.json"
    norm = load_norm(norm_path)
    print(f"Selecting the fixed rollout_eval lot; evaluation workers={workers}", flush=True)
    scenarios = select_e1_baseline_scenarios()
    expert_report = evaluate_policy(scenarios, None)
    lot = [dict(n_agents=ep.n_agents, seed=ep.seed) for ep in expert_report.episodes]
    if Counter(ep["n_agents"] for ep in lot) != {2: 50, 5: 50} or len({ep["seed"] for ep in lot}) != 100:
        raise ValueError("Expected 100 distinct scenarios with 50 per agent count")
    expert = _metrics(expert_report)
    provenance = dict(
        prereg_commit=prereg_commit, dataset_config_sha256=dataset_sha, norm_sha256=_sha256(norm_path),
        scenario_sha256=sha256(json.dumps(lot, sort_keys=True).encode()).hexdigest(),
        expert_trajectory_sha256=sha256(
            "".join(ep.trajectory_sha256 for ep in expert_report.episodes).encode()
        ).hexdigest(),
    )

    runs = []
    for seed in SEEDS:
        plans = build_batch_plans(DATASET, batch_seed=seed)
        common = plans["Uniform"].batches[PHASE1_END:]
        if len({plan.batch_multiset_hash for plan in plans.values()}) != 1 or any(
            (plan.total_updates, plan.phase1_end_update, plan.dropped_frames, plan.checkpoint_updates)
            != (TOTAL_UPDATES, PHASE1_END, 413, CHECKPOINTS)
            or not np.array_equal(plan.batches[PHASE1_END:], common)
            for plan in plans.values()
        ):
            raise ValueError(f"seed={seed}: CUR-1 triplet disagrees with the preregistration")
        for regime in REGIMES:
            runs.append(_evaluate_run(seed, regime, plans[regime], norm, scenarios, provenance, workers))

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    _write_json(SUMMARY, dict(
        prereg_commit=prereg_commit, dataset_config_sha256=dataset_sha,
        expert=expert, scenarios=lot, runs=runs, summary_by_regime=_summarize(runs, expert),
    ))
    print(f"Wrote {SUMMARY.relative_to(THESIS)} in {monotonic() - started:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "The E1 baseline runner is already active.\n")
        _run(args.workers)


if __name__ == "__main__":
    main()
