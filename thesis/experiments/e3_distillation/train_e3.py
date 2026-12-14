"""Run CCR06-03 with python -B -m experiments.e3_distillation.train_e3."""

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ml.dataset.schema import file_sha256
from ml.models.e3_inputs import load_privileged_norm
from ml.train_bc import _deterministic_training
from ml.train_e3 import PARAMETERS, TrainingConfig, train_seed
from tools.dod import THESIS, check_ccr06_prereg, git


SEEDS = tuple(range(5))
PRIVILEGED_DIGEST = "0e0718c4dd5f303589fa0fd17aaa4cf00a446cd16f46abf7fa6decc8d592868e"


def train_all(config: TrainingConfig, bc: dict[int, dict], workers: int, deadline: float) -> list[dict]:
    """Schedule every seed independently of the teachers' training losses."""
    if workers == 1:
        results = [train_seed(config, seed, bc[seed], deadline) for seed in SEEDS]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            tasks = [pool.submit(train_seed, config, seed, bc[seed], deadline) for seed in SEEDS]
            results = [task.result() for task in tasks]
    rows = {(row["model"], row["seed"]): row for group in results for row in group}
    return [rows[model, seed] for model in PARAMETERS for seed in SEEDS]


def _official_head() -> dict[str, str]:
    if git("branch", "--show-current").decode().strip() != "c3/ccr06-e3" or git("status", "--porcelain"):
        raise ValueError("CCR06-03 requires a clean c3/ccr06-e3 worktree")
    provenance, _ = check_ccr06_prereg(require_empty=False)
    return provenance


def _frozen_shards(dataset: Path) -> list[Path]:
    hashes = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))["file_sha256"]
    shards = sorted((dataset / "train").glob("shard_*.npz"))
    if not shards or {path.relative_to(dataset).as_posix() for path in shards} != {
        name for name in hashes if Path(name).match("train/shard_*.npz")
    }:
        raise ValueError("D2/train shard inventory differs from the frozen manifest")
    for name, digest in hashes.items():
        if file_sha256(dataset / name) != digest:
            raise ValueError(f"D2 frozen input SHA-256 mismatch: {name}")
    return shards


def run_official(workers: int, deadline: float) -> Path:
    """Verify the committed protocol, train all seeds, export and publish the summary."""
    from ml.export_e3 import export_students

    provenance = _official_head()
    root = THESIS / "runs/e3"
    dataset = THESIS / "data/d2"
    bc_root = THESIS / "runs/e1_v2"
    privileged_path = root / "norm_privileged.json"
    privileged = load_privileged_norm(privileged_path, PRIVILEGED_DIGEST)
    check_ccr06_prereg(require_empty=False, run=privileged["provenance"])
    config = TrainingConfig(root, dataset, bc_root, provenance, PRIVILEGED_DIGEST)
    shards = _frozen_shards(dataset)
    history = json.loads((bc_root / "training.json").read_text(encoding="utf-8"))["runs"]
    uniform = [row for row in history if row["regime"] == "Uniform"]
    bc = {row["seed"]: row for row in uniform}
    if len(uniform) != len(SEEDS) or set(bc) != set(SEEDS):
        raise ValueError("CCR-05 Uniform must contain exactly one run per seed")

    with (root / ".training.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = train_all(config, bc, workers, deadline)
        if monotonic() >= deadline:
            raise TimeoutError("CCR06-03 deadline reached before ONNX export")
        with np.load(shards[0], allow_pickle=False) as shard:
            raw = shard["obs56"]
        observations = raw[np.linspace(0, len(raw) - 1, num=32, dtype=np.int64)]
        with _deterministic_training():
            export_students(root, rows, observations)
        if _official_head() != provenance or file_sha256(privileged_path) != PRIVILEGED_DIGEST:
            raise ValueError("CCR06-03 execution provenance changed during training")
        summary = root / "training.json"
        with TemporaryDirectory(prefix=".summary-", dir=root) as temp:
            staged = Path(temp) / summary.name
            staged.write_text(json.dumps({"runs": rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            staged.replace(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, len(SEEDS) + 1), default=len(SEEDS))
    parser.add_argument("--max-seconds", type=int, default=21600, help="execution budget including training")
    args = parser.parse_args()
    if not 0 < args.max_seconds <= 21600:
        parser.error("--max-seconds must be between 1 and 21600")
    summary = run_official(args.workers, monotonic() + args.max_seconds)
    print(f"Published {summary.relative_to(THESIS)} with 20 trained checkpoints and 10 audited ONNX exports.")


if __name__ == "__main__":
    main()
