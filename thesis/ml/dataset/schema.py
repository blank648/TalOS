"""Configuration, shard layout and validation for DATA-1."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import yaml

from sim2d.scenario import seed_ranges


THESIS = Path(__file__).resolve().parents[2]
OBS_VERSION = "obs56-v1"
GENERATOR_VERSION = "1.0.0"
FRAME_STRIDE = 5
V_MAX = 0.50
DELTA_MAX = 0.4614
MIN_TRAIN_FRAMES = 300_000
SPLIT_FLEETS = {
    "train": (1, 2, 3, 4, 5),
    "val": (1, 2, 3, 4, 5),
    "test": (1, 2, 3, 4, 5),
    "heldout_n10": (10,),
}
SHARD_FIELDS = {
    "obs56": (np.dtype("float32"), (56,)),
    "act": (np.dtype("float32"), (2,)),
    "scan360": (np.dtype("uint16"), (360,)),
    "nbrs_all": (np.dtype("float32"), (9, 6)),
    "ep_id": (np.dtype("int32"), ()),
    "agent_id": (np.dtype("uint8"), ()),
    "tick": (np.dtype("int32"), ()),
    "C": (np.dtype("float32"), ()),
}
MANIFEST_FIELDS = {
    "dataset_id", "config_sha256", "git_sha", "obs_version", "talos_core_version",
    "generator_version", "splits", "rejection_rate", "expert", "difficulty",
    "file_sha256",
}
EPISODE_FIELDS = {
    "ep_id", "seed", "split", "N", "sigma_drift", "landmark_q", "routes",
    "d_min_nom", "S_prox", "S_N", "S_sigma", "C", "expert_outcome", "n_frames",
}


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    dataset_id: str
    config_sha256: str
    frames_per_shard: int
    max_attempts: int
    heldout_max_attempts: int
    splits: dict[str, dict[int, int]]

    @property
    def output(self) -> Path:
        return THESIS / "data" / self.dataset_id

    def attempts_for(self, split: str) -> int:
        return self.heldout_max_attempts if split == "heldout_n10" else self.max_attempts


def load_config(path: Path) -> DatasetConfig:
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or config.get("dataset_id") != "d0":
        raise ValueError("DATA-1 requires dataset_id: d0")
    for key, lower, upper in (
        ("frames_per_shard", 1, 50_000),
        ("max_attempts", 1, 1_000_000),
        ("heldout_max_attempts", 512, 1_000_000),
    ):
        value = config.get(key)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{key} must be an integer in [{lower}, {upper}]")

    splits = config.get("splits")
    if not isinstance(splits, dict) or splits.keys() != SPLIT_FLEETS.keys():
        raise ValueError("splits must contain train, val, test and heldout_n10")
    for split, fleets in SPLIT_FLEETS.items():
        counts = splits[split]
        if not isinstance(counts, dict) or counts.keys() != set(fleets):
            raise ValueError(f"{split}: expected episode counts for N={fleets}")
        if any(type(count) is not int or count < 1 for count in counts.values()):
            raise ValueError(f"{split}: episode counts must be positive integers")
    return DatasetConfig(
        "d0", sha256(raw).hexdigest(), config["frames_per_shard"],
        config["max_attempts"], config["heldout_max_attempts"], splits,
    )


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def difficulty_statistics(episodes: list[dict]) -> dict:
    """Compute three equal-size frame groups from the train episode scores."""
    train = sorted((row for row in episodes if row["split"] == "train"),
                   key=lambda row: (row["C"], row["ep_id"]))
    scores = np.repeat(
        np.array([row["C"] for row in train], dtype=np.float32),
        [row["n_frames"] for row in train],
    ).astype(np.float64)
    if len(scores) < 3:
        raise ValueError("train must contain at least three frames")
    thirds = [
        {"n_frames": len(group), "min": float(group[0]), "max": float(group[-1]),
         "mean": float(group.mean()), "std": float(group.std())}
        for group in np.array_split(scores, 3)
    ]
    return {
        "min": float(scores[0]), "max": float(scores[-1]), "std": float(scores.std()),
        "train_thirds": thirds,
    }


def dataset_files(root: Path, manifest: dict) -> set[str]:
    expected = {"episodes.jsonl", "norm.json"}
    if manifest["splits"].keys() != SPLIT_FLEETS.keys():
        raise ValueError("unexpected manifest splits")
    for split, counts in manifest["splits"].items():
        if any(type(counts[key]) is not int or counts[key] < 1
               for key in ("episodes", "frames", "shards")):
            raise ValueError(f"{split}: invalid manifest counts")
        paths = {f"{split}/shard_{index:03d}.npz" for index in range(counts["shards"])}
        actual = {path.relative_to(root).as_posix() for path in (root / split).glob("*.npz")}
        if actual != paths:
            raise ValueError(f"{split}: missing or unexpected shards")
        expected.update(paths)
    return expected


def verify_dataset(root: Path, manifest: dict, config: DatasetConfig) -> None:
    """Validate provenance, the inventory and every persisted payload checksum."""
    if not MANIFEST_FIELDS <= manifest.keys():
        raise ValueError("missing manifest fields")
    for key, expected in (
        ("dataset_id", config.dataset_id), ("config_sha256", config.config_sha256),
        ("obs_version", OBS_VERSION), ("generator_version", GENERATOR_VERSION),
    ):
        if manifest[key] != expected:
            raise ValueError(f"unexpected manifest {key}")
    expected = dataset_files(root, manifest)
    hashes = manifest["file_sha256"]
    if hashes.keys() != expected:
        raise ValueError("manifest checksum inventory does not match dataset files")
    for name in sorted(expected):
        if file_sha256(root / name) != hashes[name]:
            raise ValueError(f"checksum mismatch: {name}")

    rows = [json.loads(line) for line in
            (root / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    episode_ids, seeds = set(), set()
    split_seeds = seed_ranges()
    totals = {split: dict.fromkeys(SPLIT_FLEETS[split], 0) for split in SPLIT_FLEETS}
    frames = dict.fromkeys(SPLIT_FLEETS, 0)
    for row in rows:
        if not EPISODE_FIELDS <= row.keys():
            raise ValueError("missing episode fields")
        split, n = row["split"], row["N"]
        if (split not in SPLIT_FLEETS or n not in SPLIT_FLEETS[split]
                or row["seed"] not in split_seeds[split]):
            raise ValueError(f"episode {row['ep_id']}: inconsistent split")
        if row["ep_id"] in episode_ids or row["seed"] in seeds:
            raise ValueError(f"episode {row['ep_id']}: duplicate ID or seed")
        episode_ids.add(row["ep_id"])
        seeds.add(row["seed"])
        totals[split][n] += 1
        frames[split] += row["n_frames"]
    if totals != config.splits:
        raise ValueError("episode counts do not match config")
    for split, counts in manifest["splits"].items():
        if counts["episodes"] != sum(totals[split].values()) or counts["frames"] != frames[split]:
            raise ValueError(f"{split}: episode metadata disagrees with manifest counts")
    if frames["train"] < MIN_TRAIN_FRAMES or manifest["difficulty"] != difficulty_statistics(rows):
        raise ValueError("train frame count or difficulty statistics do not match")
