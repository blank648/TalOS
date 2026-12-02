"""Deterministic D1 derivation and publication checks against a local D0 fixture."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from ml.dataset import filter_d1, schema
from sim2d.params import load_vehicle_params
from sim2d.scenario import sample_scenario, seed_ranges


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(root):
    return {path.relative_to(root): (schema.file_sha256(path), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def datasets(tmp_path, monkeypatch):
    source = tmp_path / "d0"
    source.mkdir()
    splits = {split: dict.fromkeys(fleets, 1) for split, fleets in schema.SPLIT_FLEETS.items()}
    capacity = 7
    source_config = schema.DatasetConfig("d0", "fixture", capacity, 128, 512, splits)
    config_path = tmp_path / "dataset_d1.yaml"
    config_path.write_text(yaml.safe_dump({
        "dataset_id": "d1", "source_dataset": "d0", "filter": "tick * dt >= start_delay[agent]",
        "frames_per_shard": capacity, "splits": splits,
    }), encoding="utf-8")

    dt = load_vehicle_params().dt
    boundary_seed = seed_ranges()["train"].start
    boundary_ep = 0

    def scenario(seed, n):
        sampled = sample_scenario(seed, n)
        if seed == boundary_seed:
            sampled = replace(sampled, agents=(replace(sampled.agents[0], start_delay=10 * dt),))
        return sampled

    monkeypatch.setattr(filter_d1, "sample_scenario", scenario)
    monkeypatch.setattr(schema, "MIN_TRAIN_FRAMES", 3)

    rows, counts, expected, removed = [], {}, {}, {}
    for split_index, (split, fleets) in enumerate(splits.items()):
        (source / split).mkdir()
        frames, keep = [], []
        for offset, n in enumerate(fleets):
            ep_id, seed = len(rows), seed_ranges()[split].start + offset
            agents = scenario(seed, n).agents
            for base_tick in (0, 5, 10, 15, 20, 200):
                for agent in agents:
                    tick = base_tick + agent.agent_id % schema.FRAME_STRIDE
                    frames.append((ep_id, agent.agent_id, tick))
                    keep.append(tick * dt >= agent.start_delay)
            rows.append({
                "ep_id": ep_id, "seed": seed, "split": split, "N": n, "sigma_drift": 0.075,
                "landmark_q": "SW", "routes": [{"entry": a.entry, "maneuver": a.maneuver} for a in agents],
                "d_min_nom": None, "S_prox": 0.0, "S_N": (n - 1) / 9, "S_sigma": 0.5,
                "C": ((n - 1) / 9 + 0.5) / 3,
                "expert_outcome": {"success": [True] * n, "collisions": 0, "timeouts": 0, "deadlock": False},
                "n_frames": 6 * n,
            })

        size = len(frames)
        arrays = {}
        for name, (dtype, shape) in schema.SHARD_FIELDS.items():
            values = np.arange(size * int(np.prod(shape))).reshape(size, *shape)
            arrays[name] = (values + split_index * 100).astype(dtype)
        for name, values in zip(("ep_id", "agent_id", "tick"), zip(*frames, strict=True), strict=True):
            arrays[name][:] = values
        arrays["act"][:, 0] = -0.0
        arrays["C"][:] = [rows[ep_id]["C"] for ep_id, _, _ in frames]
        for index, start in enumerate(range(0, size, capacity)):
            np.savez(source / split / f"shard_{index:03d}.npz",
                     **{name: array[start:start + capacity] for name, array in arrays.items()})
        counts[split] = {"episodes": len(fleets), "frames": size, "shards": index + 1}
        expected[split] = {name: array[keep] for name, array in arrays.items()}
        removed[split] = size - sum(keep)

    (source / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (source / "norm.json").write_text("{}\n", encoding="utf-8")
    manifest = {
        "dataset_id": "d0", "config_sha256": "fixture", "git_sha": "fixture",
        "obs_version": schema.OBS_VERSION, "generator_version": schema.GENERATOR_VERSION,
        "talos_core_version": "fixture", "splits": counts, "expert": {"fixture": True},
        "rejection_rate": {"1": 0.0}, "difficulty": schema.difficulty_statistics(rows),
    }
    manifest["file_sha256"] = {name: schema.file_sha256(source / name)
                               for name in schema.dataset_files(source, manifest)}
    path = source / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(filter_d1, "_D0_MANIFEST_SHA256", schema.file_sha256(path))
    config = filter_d1.load_config(config_path, source_config)
    return config, source_config, rows, expected, removed, boundary_ep


def test_derivation_preserves_rows_and_recomputes_metadata(tmp_path, datasets):
    config, source_config, rows, expected, removed, boundary_ep = datasets
    source, root = tmp_path / "d0", tmp_path / "d1"
    before = _snapshot(source)
    filter_d1.generate(config, source_config, data_dir=tmp_path)
    assert _snapshot(source) == before

    manifest = _read_json(root / "manifest.json")
    assert schema.MANIFEST_FIELDS <= manifest.keys()
    assert manifest["dataset_id"] == "d1"
    assert manifest["config_sha256"] == schema.file_sha256(tmp_path / "dataset_d1.yaml")
    assert manifest["source_dataset_id"] == "d0"
    assert manifest["source_manifest_sha256"] == before[Path("manifest.json")][0]
    assert manifest["removed_frames_by_split"] == removed
    inventory = schema.dataset_files(root, manifest)
    assert manifest["file_sha256"] == {name: schema.file_sha256(root / name) for name in inventory}
    for field in ("expert", "rejection_rate"):
        assert manifest[field] == _read_json(source / "manifest.json")[field]

    retained = {}
    for split, fields in expected.items():
        collected = {name: [] for name in schema.SHARD_FIELDS}
        for name in sorted(name for name in inventory if name.startswith(f"{split}/")):
            with np.load(root / name, allow_pickle=False) as shard:
                assert shard.files == list(schema.SHARD_FIELDS)
                assert 0 < len(shard["tick"]) <= config.frames_per_shard
                for field in collected:
                    collected[field].append(shard[field])
        for field, chunks in collected.items():
            actual, original = np.concatenate(chunks), fields[field]
            assert (actual.dtype, actual.shape, actual.tobytes()) == (
                original.dtype, original.shape, original.tobytes()
            )
        phase = np.bincount(fields["tick"] % schema.FRAME_STRIDE, minlength=schema.FRAME_STRIDE)
        assert manifest["splits"][split] == {
            "episodes": len(config.splits[split]), "frames": len(fields["tick"]),
            "shards": len(collected["tick"]), "frames_by_phase": phase.tolist(),
        }
        ids, totals = np.unique(fields["ep_id"], return_counts=True)
        retained.update(zip(ids, totals, strict=True))

    train = expected["train"]
    boundary = train["ep_id"] == boundary_ep
    assert train["tick"][boundary].tolist() == [10, 15, 20, 200]
    assert np.signbit(train["act"][boundary, 0]).all()
    derived_rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    assert derived_rows == [{**row, "n_frames": retained[row["ep_id"]]} for row in rows]
    assert manifest["difficulty"] == schema.difficulty_statistics(derived_rows)
    norm = _read_json(root / "norm.json")
    obs = train["obs56"].astype(np.float64)
    np.testing.assert_allclose(norm["mean"], obs.mean(axis=0), rtol=0, atol=1e-10)
    np.testing.assert_allclose(norm["std"], obs.std(axis=0), rtol=0, atol=1e-7)
    assert (norm["v_max"], norm["delta_max"]) == (schema.V_MAX, schema.DELTA_MAX)


def test_atomic_publish_cleans_up_and_reuses(tmp_path, monkeypatch, datasets):
    config, source_config, *_ = datasets
    source, root = tmp_path / "d0", tmp_path / "d1"
    before = _snapshot(source)
    rename = Path.rename
    stages = []

    def publish(stage, target):
        if target != root:
            return rename(stage, target)
        assert not root.exists()
        stages.append(stage.parent)
        schema.verify_dataset(stage, _read_json(stage / "manifest.json"), config)
        if len(stages) == 1:
            raise OSError("injected publication failure")
        return rename(stage, target)

    monkeypatch.setattr(Path, "rename", publish)
    def generate():
        filter_d1.generate(config, source_config, data_dir=tmp_path)

    with pytest.raises(OSError, match="injected publication failure"):
        generate()
    assert not root.exists()
    assert not stages[0].exists()

    generate()
    published = _snapshot(root)
    generate()
    assert _snapshot(root) == published
    assert len(stages) == 2
    assert not stages[1].exists()
    assert _snapshot(source) == before
