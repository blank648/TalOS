"""Evaluate E1-v2 and E2 on the ordered, frozen CCR-05 benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import talos_py
import torch

from ml.dataset.schema import file_sha256
from ml.eval.rollout import evaluate_fixed_lot
from ml.models.policy import OBS_TRANSFORM_VERSION, load_norm
from tools.dod import check_ccr05_prereg

from .report_e1_v2 import E1, E2, block_metrics, make_summary, write_report_and_figures
from .train_e1_v2 import CHECKPOINTS, DATASET, PHASE1, REGIMES, RUNS, THESIS, UPDATES, _check_execution


RESULTS = THESIS / "results/e1_v2"
EVAL_UPDATES = sorted({PHASE1, *CHECKPOINTS})
POLICIES = tuple(product(REGIMES, range(5)))
LOT_COUNTS = {E1: {2: 50, 5: 50}, E2: {10: 80}}


def _checkpoint_paths() -> dict[tuple[str, int, int], Path]:
    manifest_path = DATASET / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_digest = file_sha256(manifest_path)
    norm_path = DATASET / "norm.json"
    if file_sha256(norm_path) != manifest["file_sha256"]["norm.json"]:
        raise ValueError("D2/train normalization differs from its manifest")
    norm = load_norm(norm_path)
    rows = json.loads((RUNS / "training.json").read_text(encoding="utf-8"))["runs"]
    runs = {(row["regime"], row["seed"]): row for row in rows}
    if len(rows) != len(POLICIES) or runs.keys() != set(POLICIES):
        raise ValueError("Expected the 15 CCR05-03 training runs")

    paths = {}
    for (regime, seed), row in runs.items():
        if (row["phase1_end_update"], row["U"], row["manifest_sha256"], row["masked_obs_indices"]) != (
            PHASE1, UPDATES, manifest_digest, [3],
        ) or set(row["checkpoint_paths"]) != set(map(str, EVAL_UPDATES)):
            raise ValueError(f"Training metadata differs from CCR-05 for {regime}, seed={seed}")
        for update in EVAL_UPDATES:
            path = RUNS / row["checkpoint_paths"][str(update)]
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            expected = dict(regime=regime, seed=seed, update=update, norm=norm,
                            masked_obs_indices=(3,), obs_transform_version=OBS_TRANSFORM_VERSION)
            if any(checkpoint.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Unexpected E1-v2 checkpoint metadata: {path}")
            paths[regime, seed, update] = path
    return paths


def _cached_rollout(ids, checkpoint, *, key, signature, executor) -> list[dict]:
    regime, seed, split, update = key
    digest = None if checkpoint is None else file_sha256(checkpoint)
    inputs = dict(signature, block=key, ids=ids, checkpoint_sha256=digest)
    cache_id = sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory = RUNS / "rollout_cache" / split
    path = directory / f"{regime}-{seed}-{update}-{cache_id}.json"
    if path.is_file():
        episodes = json.loads(path.read_text(encoding="utf-8"))
    else:
        episodes = [asdict(ep) for ep in evaluate_fixed_lot(
            ids, checkpoint, split=split, checkpoint_sha256=digest, executor=executor,
        )]
        _check_ids(ids, episodes)
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
            staged = Path(stream.name)
            try:
                json.dump(episodes, stream, separators=(",", ":"), allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
    _check_ids(ids, episodes)
    return episodes


def _check_ids(ids, episodes) -> None:
    if [(ep["n_agents"], ep["seed"]) for ep in episodes] != list(ids):
        raise ValueError("Rollout episode IDs differ from the ordered CCR-05 lot")


def _publish_results(summary: dict) -> None:
    with TemporaryDirectory(prefix=".results-", dir=RUNS) as tmp:
        output = Path(tmp) / "e1_v2"
        output.mkdir()
        write_report_and_figures(output, summary, REGIMES, EVAL_UPDATES, PHASE1, UPDATES)
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        _check_execution(summary["provenance"]["execution_commit"])
        output.rename(RESULTS)


def run(workers: int) -> None:
    provenance, lots = check_ccr05_prereg(require_empty=False)
    _check_execution(provenance["execution_commit"])
    if RESULTS.exists():
        raise FileExistsError(RESULTS)
    paths = _checkpoint_paths()
    signature = dict(provenance=provenance, python=platform.python_version(),
                     machine=platform.machine(), numpy=np.__version__, torch=str(torch.__version__),
                     native_sha256=file_sha256(Path(talos_py.__file__)))

    blocks, experts = [], {}
    grid = [("expert", None, split, None) for split in LOT_COUNTS]
    for regime, seed in POLICIES:
        grid.extend((regime, seed, E1, update) for update in EVAL_UPDATES)
        grid.append((regime, seed, E2, UPDATES))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=torch.set_num_threads, initargs=(1,)) as executor:
        for regime, seed, split, update in grid:
            key = regime, seed, split, update
            checkpoint = None if regime == "expert" else paths[regime, seed, update]
            episodes = _cached_rollout(lots[split], checkpoint, key=key, signature=signature, executor=executor)
            if regime == "expert":
                if any(ep["admissibility_violation"] for ep in episodes):
                    raise ValueError(f"Expert admission differs from the frozen {split} benchmark")
                experts[split] = episodes
            by_n = block_metrics(episodes, experts[split])
            if {int(n): row["episodes"] for n, row in by_n.items()} != LOT_COUNTS[split]:
                raise ValueError(f"Unexpected episode counts for {split}")
            blocks.append(dict(regime=regime, policy_seed=seed, split=split, update=update,
                               episodes=episodes, by_n=by_n))
            print(f"[{len(blocks)}/{len(grid)}] {split} {regime} seed={seed} u={update}", flush=True)

    _publish_results(make_summary(provenance, blocks, PHASE1, UPDATES))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.workers)


if __name__ == "__main__":
    main()
