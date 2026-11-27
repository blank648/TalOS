"""Fixed CPU minibatch plans for the CUR-1 comparison."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


BATCH_SIZE = 256
COMMON_EPOCHS = 2
CHECKPOINT_COUNT = 10


@dataclass(frozen=True, slots=True, eq=False)
class BatchPlan:
    """An ordered schedule of zero-based global train frame indices.

    Each row of ``batches`` is one update. Frame IDs for ``train_shards[i]``
    occupy ``[shard_offsets[i], shard_offsets[i + 1])`` in shard row order.
    Checkpoints count completed updates. Third counts are in easy, medium,
    hard order, regardless of the plan's regime.
    """

    train_shards: tuple[Path, ...]
    shard_offsets: tuple[int, ...]
    batches: NDArray[np.int64]
    third_batch_counts: tuple[int, int, int]
    dropped_frames: int
    phase1_end_update: int
    checkpoint_updates: tuple[int, ...]
    batch_multiset_hash: str
    batch_sequence_hash: str

    @property
    def total_updates(self) -> int:
        return len(self.batches)


def _episode_cuts(frame_counts: list[int]) -> tuple[int, int]:
    """Minimize the total distance to the ideal cuts with three nonempty groups."""
    if len(frame_counts) < 3:
        raise ValueError("CUR-1 requires at least three train episodes")

    prefixes = list(accumulate(frame_counts, initial=0))
    total = prefixes[-1]
    first_cut = 1
    best = (abs(3 * prefixes[1] - total) + abs(3 * prefixes[2] - 2 * total), 1, 2)
    for second_cut in range(3, len(frame_counts)):
        # Keep the closest first cut that still leaves a nonempty middle third.
        candidate = second_cut - 1
        if abs(3 * prefixes[candidate] - total) < abs(3 * prefixes[first_cut] - total):
            first_cut = candidate
        error = abs(3 * prefixes[first_cut] - total) + abs(3 * prefixes[second_cut] - 2 * total)
        best = min(best, (error, first_cut, second_cut))
    return best[1], best[2]


def build_batch_plans(dataset_dir: str | Path, batch_seed: int) -> dict[str, BatchPlan]:
    """Build the ``Uniform``, ``Curriculum`` and ``Anti`` plans as one triplet.

    Each hash covers the full schedule. A batch is encoded as 256 little-endian
    int64 frame indices in row order. The multiset hash sorts those byte strings
    and includes every occurrence across the three passes.
    """
    root = Path(dataset_dir)
    with (root / "episodes.jsonl").open(encoding="utf-8") as stream:
        episodes = sorted(
            (row for row in map(json.loads, stream) if row["split"] == "train"),
            key=lambda row: (row["C"], row["ep_id"]),
        )
    episode_ids = [row["ep_id"] for row in episodes]
    frame_counts = [row["n_frames"] for row in episodes]
    if len(set(episode_ids)) != len(episode_ids) or any(count < 1 for count in frame_counts):
        raise ValueError("invalid train episode IDs or frame counts")
    easy_end, medium_end = _episode_cuts(frame_counts)

    train_shards = tuple(sorted(
        (root / "train").glob("shard_*.npz"),
        key=lambda path: int(path.stem.removeprefix("shard_")),
    ))
    if not train_shards:
        raise ValueError("no train shards found")
    shard_episode_ids = []
    for path in train_shards:
        with np.load(path, allow_pickle=False) as shard:
            ids = shard["ep_id"]
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"{path}: expected a one-dimensional integer ep_id array")
        shard_episode_ids.append(ids)

    shard_offsets = tuple(accumulate(map(len, shard_episode_ids), initial=0))
    frame_episode_ids = np.concatenate(shard_episode_ids)
    actual_ids, actual_counts = np.unique(frame_episode_ids, return_counts=True)
    if dict(zip(actual_ids, actual_counts)) != dict(zip(episode_ids, frame_counts)):
        raise ValueError("train shard episode IDs or frame counts disagree with episodes.jsonl")

    rng = np.random.Generator(np.random.PCG64(batch_seed))
    thirds = []
    for group in (
        episode_ids[:easy_end], episode_ids[easy_end:medium_end], episode_ids[medium_end:]
    ):
        indices = np.flatnonzero(np.isin(frame_episode_ids, group))
        rng.shuffle(indices)
        usable = len(indices) // BATCH_SIZE * BATCH_SIZE
        thirds.append(indices[:usable].reshape(-1, BATCH_SIZE))
    easy, medium, hard = thirds
    fixed = np.concatenate(thirds, dtype=np.int64)
    phase1_end = len(fixed)
    total_updates = (1 + COMMON_EPOCHS) * phase1_end
    if total_updates < CHECKPOINT_COUNT:
        raise ValueError("insufficient train batches for ten distinct CUR-1 checkpoints")
    checkpoints = tuple(
        round(k * total_updates / CHECKPOINT_COUNT) for k in range(1, CHECKPOINT_COUNT + 1)
    )

    # Reject data that cannot produce distinct Curriculum and Anti sequences.
    if sum(bool(len(third)) for third in thirds) < 2:
        raise ValueError("CUR-1 requires batches from at least two difficulty thirds")
    anti = np.concatenate((hard, medium, easy), dtype=np.int64)
    common = fixed[rng.permutation(phase1_end)]
    # Keep Uniform distinct even when a small permutation matches a staged order.
    uniform = fixed[rng.permutation(phase1_end)]
    while np.array_equal(uniform, fixed) or np.array_equal(uniform, anti):
        uniform = fixed[rng.permutation(phase1_end)]
    phase2 = np.tile(common, (COMMON_EPOCHS, 1))

    sorted_batches = sorted(batch.tobytes() for batch in fixed.astype("<i8", copy=False))
    multiset_hash = sha256()
    for batch in sorted_batches:
        multiset_hash.update(batch * (1 + COMMON_EPOCHS))
    batch_multiset_hash = multiset_hash.hexdigest()

    plans = {}
    for regime, phase1 in (("Uniform", uniform), ("Curriculum", fixed), ("Anti", anti)):
        batches = np.concatenate((phase1, phase2))
        batches.setflags(write=False)
        plans[regime] = BatchPlan(
            train_shards=train_shards,
            shard_offsets=shard_offsets,
            batches=batches,
            third_batch_counts=(len(easy), len(medium), len(hard)),
            dropped_frames=shard_offsets[-1] - phase1_end * BATCH_SIZE,
            phase1_end_update=phase1_end,
            checkpoint_updates=checkpoints,
            batch_multiset_hash=batch_multiset_hash,
            batch_sequence_hash=sha256(batches.astype("<i8", copy=False).tobytes()).hexdigest(),
        )
    return plans
