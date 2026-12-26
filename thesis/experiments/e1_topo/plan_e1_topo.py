"""Publish the five preregistered E1-topo matched-exposure plans."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ml.dataset.schema import THESIS, file_sha256
from tools.dod import (
    CCR07_REGIMES,
    CCR08_CELLS,
    CCR08_QUOTAS,
    CCR08_TOPOLOGIES,
    audit_ccr08_dataset,
    check_ccr08_prereg,
    git,
)


BASE = "b812d08b1011d444cfe5d65cef921494db31b2b5"
DATA = THESIS / "data/d3"
RUNS = THESIS / "runs/e1_topo"
RESULTS = THESIS / "results/e1_topo"
BATCH_SIZE = 256
SEEDS = range(5)
EXPECTED_LENGTH = 3624
EXPECTED_UPDATES = 10872


def require_clean(execution_commit: str) -> None:
    head = git("rev-parse", "HEAD").decode().strip()
    if head != execution_commit or git("status", "--porcelain"):
        raise ValueError("E1-topo requires a clean working tree at the execution commit")
    if RESULTS.exists() or RESULTS.is_symlink():
        raise ValueError("The E1-topo results destination must be absent")


def cell_indices(root: Path, inventory: dict, shards: list[str]) -> dict:
    """Index frames by inventory cell in canonical shard and row order."""
    cell_ids = {cell: number for number, cell in enumerate(CCR08_CELLS)}
    ep_to_cell = {ep: cell_ids[row["topology"], row["N"]] for ep, row in inventory.items()}
    parts = {cell: [] for cell in CCR08_CELLS}
    offset = 0
    for name in shards:
        with np.load(root / name, allow_pickle=False) as shard:
            episodes = shard["ep_id"]
        cells = np.fromiter((ep_to_cell[ep] for ep in episodes), dtype=np.int8, count=len(episodes))
        for cell, number in cell_ids.items():
            parts[cell].append(np.flatnonzero(cells == number) + offset)
        offset += len(episodes)
    return {cell: np.concatenate(rows, dtype=np.int64) for cell, rows in parts.items()}


def compute_budget(cells: dict) -> dict:
    """Compute and disclose the matched fleet-size minima and per-cell omissions."""
    minima = {
        n: min(len(cells[topology, n]) // BATCH_SIZE for topology in CCR08_TOPOLOGIES)
        for n in CCR08_QUOTAS
    }
    if min(minima.values()) <= 0:
        raise ValueError("G7 requires at least one matched batch per fleet size")
    k = sum(minima.values())
    return dict(
        K=k, L=3 * k, U=9 * k, m_N={str(n): m for n, m in minima.items()},
        cells=[
            dict(topology=topology, N=n, retained=len(cells[topology, n]),
                 omitted=len(cells[topology, n]) - BATCH_SIZE * minima[n])
            for topology, n in CCR08_CELLS
        ],
    )


def make_triplet(cells: dict, budget: dict, seed: int) -> dict[str, np.ndarray]:
    """Draw one advancing PCG64 stream per seed and share both Phase 2 passes."""
    rng = np.random.Generator(np.random.PCG64(seed))
    blocks = []
    for topology in CCR08_TOPOLOGIES:
        selected = []
        for n in CCR08_QUOTAS:
            indices = cells[topology, n].copy()
            rng.shuffle(indices)
            selected.append(indices[:BATCH_SIZE * budget["m_N"][str(n)]])
        pool = np.concatenate(selected)
        rng.shuffle(pool)
        blocks.append(pool.reshape(budget["K"], BATCH_SIZE))
    curriculum = np.concatenate(blocks)
    common = curriculum[rng.permutation(budget["L"])]
    uniform = curriculum[rng.permutation(budget["L"])]
    anti = np.concatenate(blocks[::-1])
    return {
        regime: np.concatenate((first, common, common), dtype=np.int64)
        for regime, first in zip(CCR07_REGIMES, (curriculum, uniform, anti), strict=True)
    }


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def publish() -> None:
    provenance, _ = check_ccr08_prereg(require_empty=False)
    head = provenance["execution_commit"]
    require_clean(head)
    if git("rev-list", "--parents", "-n", "1", head).decode().split() != [head, BASE]:
        raise ValueError("Plan publication requires the single code commit directly after the ticket base")
    paths = ("thesis/runs/e1_topo", "thesis/results/e1_topo")
    if git("ls-files", "--", *paths) or git("log", "--all", "--full-history", "--format=%H", "--", *paths):
        raise ValueError("An E1-topo destination already exists in the index or reachable history")
    if RUNS.exists() or RUNS.is_symlink():
        raise ValueError("The E1-topo plan destination must be absent")

    manifest, inventory, shards = audit_ccr08_dataset()
    cells = cell_indices(DATA, inventory, shards)
    budget = compute_budget(cells)
    if (budget["L"], budget["U"]) != (EXPECTED_LENGTH, EXPECTED_UPDATES):
        raise ValueError(f"G7 budget differs from the ticket: L={budget['L']} U={budget['U']}")
    if sum(row["retained"] for row in budget["cells"]) != manifest["splits"]["train"]["frames"]:
        raise ValueError("G7 cell accounting differs from the D3 manifest")
    require_clean(head)
    RUNS.mkdir()
    with TemporaryDirectory(prefix=".plans-", dir=RUNS) as directory:
        stage = Path(directory)
        names = [f"plan_seed_{seed}.npz" for seed in SEEDS]
        for seed, name in zip(SEEDS, names, strict=True):
            np.savez(stage / name, **make_triplet(cells, budget, seed))
        index = dict(
            **budget, provenance=provenance, plans=names,
            plan_sha256={name: file_sha256(stage / name) for name in names},
            dataset_manifest_sha256=file_sha256(DATA / "manifest.json"),
        )
        write_json(stage / "plans.json", index)
        require_clean(head)
        for name in (*names, "plans.json"):
            (stage / name).rename(RUNS / name)
    print(json.dumps(budget, indent=2), flush=True)


if __name__ == "__main__":
    publish()
