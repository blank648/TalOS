"""Derive the DATA-1 D1 dataset from the frozen D0 shards."""

import argparse
from dataclasses import replace
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
import os
from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from sim2d.params import load_vehicle_params
from sim2d.scenario import sample_scenario

from .generate import _ShardWriter, _write_json
from .schema import (
    SHARD_FIELDS, THESIS, DatasetConfig, dataset_files, difficulty_statistics,
    file_sha256, load_config as load_source_config, verify_dataset,
)


_D0_MANIFEST_SHA256 = "f1c462c149ddffb293aab41488a21f37c59a961b831ca44f34d167f39a3d89f1"


def load_config(path: Path, source: DatasetConfig) -> DatasetConfig:
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    expected = {
        "dataset_id": "d1",
        "source_dataset": "d0",
        "filter": "tick * dt >= start_delay[agent]",
        "frames_per_shard": source.frames_per_shard,
        "splits": source.splits,
    }
    if not isinstance(config, dict) or config.keys() != expected.keys():
        raise ValueError("D1 config must declare dataset_id, source_dataset, filter, frames_per_shard and splits")
    for key, value in expected.items():
        # Compare YAML values with types intact (e.g. True is not an episode count).
        if yaml.safe_dump(config[key]) != yaml.safe_dump(value):
            raise ValueError(f"D1 config has an incompatible {key}")
    return replace(source, dataset_id="d1", config_sha256=sha256(raw).hexdigest())


def _filter_split(source: Path, writer: _ShardWriter, rows: list[dict], shards: int, dt: float) -> None:
    ordered = sorted(rows, key=lambda row: row["ep_id"])
    episode_ids = np.array([row["ep_id"] for row in ordered], dtype=np.int32)
    fleets = np.array([row["N"] for row in ordered])
    delays = np.empty((len(ordered), int(fleets.max())), dtype=np.float64)
    for index, row in enumerate(ordered):
        for agent in sample_scenario(row["seed"], row["N"]).agents:
            delays[index, agent.agent_id] = agent.start_delay

    original = np.zeros(len(ordered), dtype=np.int64)
    kept = np.zeros_like(original)
    for shard in range(shards):
        path = source / f"shard_{shard:03d}.npz"
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in SHARD_FIELDS}
        size = len(arrays["tick"])
        for name, (dtype, shape) in SHARD_FIELDS.items():
            if arrays[name].dtype != dtype or arrays[name].shape != (size, *shape):
                raise ValueError(f"{path}: invalid {name} field")

        indices = np.searchsorted(episode_ids, arrays["ep_id"])
        if np.any(indices == len(ordered)) or np.any(episode_ids[indices] != arrays["ep_id"]):
            raise ValueError(f"{path}: unexpected episode ID")
        agents = arrays["agent_id"]
        if np.any(agents >= fleets[indices]):
            raise ValueError(f"{path}: unexpected agent ID")
        mask = arrays["tick"] * dt >= delays[indices, agents]
        original += np.bincount(indices, minlength=len(ordered))
        kept += np.bincount(indices[mask], minlength=len(ordered))
        writer.append({name: array[mask] for name, array in arrays.items()})

    for row, before, after in zip(ordered, original, kept, strict=True):
        if row["n_frames"] != before:
            raise ValueError(f"episode {row['ep_id']}: source n_frames disagrees with shards")
        row["n_frames"] = int(after)
    writer.flush()


def _build(root: Path, source: Path, source_manifest: dict, config: DatasetConfig,
           source_manifest_sha256: str) -> dict:
    with (source / "episodes.jsonl").open(encoding="utf-8") as stream:
        episodes = [json.loads(line) for line in stream]
    dt = load_vehicle_params().dt
    splits, removed = {}, {}
    for split in config.splits:
        rows = [row for row in episodes if row["split"] == split]
        source_counts = source_manifest["splits"][split]
        writer = _ShardWriter(root, split, config.frames_per_shard)
        _filter_split(source / split, writer, rows, source_counts["shards"], dt)
        splits[split] = {
            "episodes": len(rows), "frames": writer.frames, "shards": writer.shards,
            "frames_by_phase": writer.phase_counts.tolist(),
        }
        removed[split] = source_counts["frames"] - writer.frames
        if split == "train":
            if not writer.frames:
                raise ValueError("D1 train has no retained frames")
            _write_json(root / "norm.json", writer.normalization())

    with (root / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for row in episodes:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    manifest = {
        "dataset_id": config.dataset_id,
        "config_sha256": config.config_sha256,
        "git_sha": check_output(["git", "rev-parse", "HEAD"], cwd=THESIS, text=True).strip(),
        "obs_version": source_manifest["obs_version"],
        "talos_core_version": source_manifest["talos_core_version"],
        "generator_version": source_manifest["generator_version"],
        "source_dataset_id": source_manifest["dataset_id"],
        "source_manifest_sha256": source_manifest_sha256,
        "splits": splits,
        "removed_frames_by_split": removed,
        "rejection_rate": source_manifest["rejection_rate"],
        "expert": source_manifest["expert"],
        "difficulty": difficulty_statistics(episodes),
    }
    manifest["file_sha256"] = {
        name: file_sha256(root / name) for name in sorted(dataset_files(root, manifest))
    }
    _write_json(root / "manifest.json", manifest)
    return manifest


def generate(config: DatasetConfig, source_config: DatasetConfig, *, data_dir: Path = THESIS / "data") -> None:
    source, root = data_dir / "d0", data_dir / "d1"
    lock = os.open(data_dir, os.O_RDONLY)
    try:
        flock(lock, LOCK_EX)
        source_bytes = (source / "manifest.json").read_bytes()
        source_sha256 = sha256(source_bytes).hexdigest()
        if source_sha256 != _D0_MANIFEST_SHA256:
            raise ValueError("D0 manifest SHA-256 differs from the frozen baseline")
        source_manifest = json.loads(source_bytes)
        verify_dataset(source, source_manifest, source_config)

        if root.is_symlink():
            raise ValueError(f"{root} must be a dataset directory")
        if root.exists():
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if (manifest["source_dataset_id"] != source_config.dataset_id
                    or manifest["source_manifest_sha256"] != source_sha256):
                raise ValueError("Existing D1 has different source provenance")
            verify_dataset(root, manifest, config)
            expected_removed = {
                split: counts["frames"] - manifest["splits"][split]["frames"]
                for split, counts in source_manifest["splits"].items()
            }
            if manifest["removed_frames_by_split"] != expected_removed:
                raise ValueError("Existing D1 removal counts disagree with D0")
            print(f"{root} verified and reused", flush=True)
        else:
            with TemporaryDirectory(prefix="talos-d1-") as directory:
                staged = Path(directory) / "d1"
                staged.mkdir()
                manifest = _build(staged, source, source_manifest, config, source_sha256)
                verify_dataset(staged, manifest, config)
                staged.rename(root)
            print(f"{root} generated", flush=True)

        for split, counts in manifest["splits"].items():
            print(f"{split}: {manifest['removed_frames_by_split'][split]} removed, {counts['frames']} kept")
    finally:
        os.close(lock)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    try:
        source = load_source_config(THESIS / "configs/dataset_d0.yaml")
        generate(load_config(args.config, source), source)
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"DATA-1: {exc}\n")


if __name__ == "__main__":
    main()
