"""DATA-1 checks against the generated D0 and independent SIM-1 replays."""

from collections import Counter, defaultdict
from dataclasses import replace
import json

import numpy as np
import pytest
import talos_py

from ml.dataset.difficulty import score_difficulty
from ml.dataset.generate import phase_for_agent
from ml.dataset.schema import (
    DELTA_MAX, EPISODE_FIELDS, FRAME_STRIDE, MANIFEST_FIELDS, MIN_TRAIN_FRAMES,
    OBS_VERSION, SHARD_FIELDS, SPLIT_FLEETS, THESIS, V_MAX, load_config, verify_dataset,
)
from sim2d.scenario import sample_scenario, seed_ranges
from sim2d.sim import Status, run_episode


@pytest.fixture(scope="module")
def d0():
    config = load_config(THESIS / "configs/dataset_d0.yaml")
    root = config.output
    assert (root / "manifest.json").is_file(), "Generate data/d0 before running the DATA-1 tests"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    episodes = [json.loads(line) for line in
                (root / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    return config, manifest, episodes


def test_difficulty_solo_overlap_and_clearance():
    scenario = replace(sample_scenario(123, 1), sigma_drift=0.15)
    solo = score_difficulty(scenario)
    assert solo.d_min_nom is None
    assert solo.S_prox == solo.S_N == 0.0
    assert solo.S_sigma == 1.0
    assert solo.C == pytest.approx(1 / 3)

    first = scenario.agents[0]
    overlap = replace(scenario, agents=tuple(replace(first, agent_id=i) for i in range(10)))
    maximum = score_difficulty(overlap)
    assert maximum.d_min_nom == 0.0
    assert maximum.S_prox == maximum.S_N == maximum.S_sigma == maximum.C == 1.0

    first = replace(first, maneuver="S")
    second = replace(first, agent_id=1, start_gap=first.start_gap + 0.40)
    separated = score_difficulty(replace(scenario, agents=(first, second)))
    assert separated.d_min_nom == pytest.approx(0.40 - 0.259)
    assert separated.S_prox == pytest.approx(1 - separated.d_min_nom / 0.259)
    assert separated.S_N == pytest.approx(1 / 9)
    assert separated.C == pytest.approx((separated.S_prox + 1 / 9 + 1) / 3)


def test_manifest_and_episode_splits(d0):
    config, manifest, episodes = d0
    assert MANIFEST_FIELDS <= manifest.keys()
    assert manifest["obs_version"] == talos_py.Obs56Result.obs_version == OBS_VERSION
    assert manifest["talos_core_version"]
    assert len(manifest["git_sha"]) == 40
    verify_dataset(config.output, manifest, config)

    split_ids = defaultdict(set)
    seeds = seed_ranges()
    for episode in episodes:
        assert EPISODE_FIELDS <= episode.keys()
        split, n = episode["split"], episode["N"]
        assert (n == 10) == (split == "heldout_n10")
        assert n in SPLIT_FLEETS[split]
        assert episode["seed"] in seeds[split]
        assert episode["ep_id"] not in split_ids[split]
        split_ids[split].add(episode["ep_id"])
        assert len(episode["routes"]) == len(episode["expert_outcome"]["success"]) == n
        assert 0.0 <= episode["C"] <= 1.0
        assert episode["C"] == pytest.approx(
            (episode["S_prox"] + episode["S_N"] + episode["S_sigma"]) / 3
        )
    assert len(set.union(*split_ids.values())) == sum(map(len, split_ids.values()))
    assert 60 <= len(split_ids["heldout_n10"]) <= 100

    expert = defaultdict(Counter)
    for row in episodes:
        outcome = row["expert_outcome"]
        expert[str(row["N"])].update({
            "episodes": 1, "success": all(outcome["success"]), "collisions": bool(outcome["collisions"]),
            "timeouts": bool(outcome["timeouts"]), "deadlock": outcome["deadlock"],
        })
    assert manifest["expert"] == expert
    rates = manifest["rejection_rate"]
    assert rates.keys() == expert.keys()
    assert all(0.0 <= rate < 1.0 for rate in rates.values())
    assert all(rates[str(n)] <= 0.20 for n in SPLIT_FLEETS["train"])
    attempted = sum(expert[n]["episodes"] / (1.0 - rates[n]) for n in rates)
    assert (attempted - len(episodes)) / attempted <= 0.20


def test_shard_schema_labels_normalization_and_g_data(d0):
    config, manifest, episodes = d0
    rows = {row["ep_id"]: row for row in episodes}
    episode_frames = Counter()
    train_scores, train_obs = [], []
    for split, info in manifest["splits"].items():
        phases = np.zeros(FRAME_STRIDE, dtype=np.int64)
        for index in range(info["shards"]):
            path = config.output / split / f"shard_{index:03d}.npz"
            with np.load(path, allow_pickle=False) as archive:
                assert set(archive.files) == SHARD_FIELDS.keys()
                arrays = {name: archive[name] for name in SHARD_FIELDS}
            count = len(arrays["act"])
            assert 0 < count <= config.frames_per_shard
            for name, (dtype, shape) in SHARD_FIELDS.items():
                assert arrays[name].dtype == dtype
                assert arrays[name].shape == (count, *shape)
                assert np.isfinite(arrays[name]).all()
            acts = arrays["act"]
            assert np.all((0.0 <= acts[:, 0]) & (acts[:, 0] <= V_MAX))
            assert np.all(np.abs(acts[:, 1]) <= np.float32(DELTA_MAX))
            assert np.all((50 <= arrays["scan360"]) & (arrays["scan360"] <= 6000))
            assert np.all((0.0 <= arrays["C"]) & (arrays["C"] <= 1.0))
            neighbors = arrays["nbrs_all"]
            assert np.isin(neighbors[..., 4], np.arange(5)).all()
            assert np.isin(neighbors[..., 5], (0, 1)).all()
            assert (neighbors[neighbors[..., 4] == 0] == 0).all()

            ids, starts, sizes = np.unique(arrays["ep_id"], return_index=True, return_counts=True)
            for ep_id, start, size in zip(ids, starts, sizes):
                row = rows[ep_id]
                assert row["split"] == split
                frames = slice(start, start + size)
                assert (arrays["ep_id"][frames] == ep_id).all()
                assert (arrays["C"][frames] == np.float32(row["C"])).all()
                assert (arrays["agent_id"][frames] < row["N"]).all()
                episode_frames[ep_id] += size
            phases += np.bincount(arrays["tick"] % FRAME_STRIDE, minlength=FRAME_STRIDE)
            if split == "train":
                train_scores.append(arrays["C"])
                train_obs.append(arrays["obs56"])
        np.testing.assert_array_equal(phases, info["frames_by_phase"])
        assert phases.sum() == info["frames"]
        assert (phases > 0).all()
        if split == "train":
            assert np.all(np.abs(phases / phases.sum() - 0.20) <= 0.05)
    assert episode_frames == {ep_id: row["n_frames"] for ep_id, row in rows.items()}

    obs = np.concatenate(train_obs, dtype=np.float64)
    assert len(obs) == manifest["splits"]["train"]["frames"] >= MIN_TRAIN_FRAMES
    norm = json.loads((config.output / "norm.json").read_text(encoding="utf-8"))
    assert (norm["v_max"], norm["delta_max"]) == (V_MAX, DELTA_MAX)
    np.testing.assert_allclose(norm["mean"], obs.mean(axis=0), atol=1e-10, rtol=0)
    np.testing.assert_allclose(norm["std"], obs.std(axis=0), atol=1e-7, rtol=0)

    scores = np.sort(np.concatenate(train_scores).astype(np.float64))
    stats = manifest["difficulty"]
    assert [stats["min"], stats["max"], stats["std"]] == pytest.approx(
        [scores[0], scores[-1], scores.std()]
    )
    thirds = stats["train_thirds"]
    assert len(thirds) == 3
    for actual, third in zip(np.array_split(scores, 3), thirds):
        assert third == pytest.approx({
            "n_frames": len(actual), "min": actual[0], "max": actual[-1],
            "mean": actual.mean(), "std": actual.std(),
        })
        assert third["std"] >= 0.05
    for left, right in zip(thirds, thirds[1:]):
        assert left["min"] < left["max"] <= right["min"] < right["max"]


@pytest.mark.parametrize(("split", "n"), (("train", 5), ("val", 2), ("test", 1), ("heldout_n10", 10)))
def test_same_seed_replays_sampled_actions(d0, split, n):
    config, manifest, episodes = d0
    episode = next(row for row in episodes if row["split"] == split and row["N"] == n)
    replay = run_episode(sample_scenario(episode["seed"], n))
    assert replay.admitted
    steps = [
        (frame.tick, step) for frame in replay.ticks for step in frame.agents
        if frame.tick % FRAME_STRIDE == phase_for_agent(episode["seed"], step.agent_id)
    ]
    assert len(steps) == episode["n_frames"]
    assert all(tick - step.scan_tick == tick % FRAME_STRIDE for tick, step in steps)
    expected = {
        "tick": [tick for tick, _ in steps],
        "agent_id": [step.agent_id for _, step in steps],
        "act": np.asarray([step.u_app for _, step in steps], dtype=np.float32),
        "obs56": np.asarray([step.obs56 for _, step in steps], dtype=np.float32),
        "scan360": np.rint(np.asarray([step.scan360 for _, step in steps]) * 1000).astype(np.uint16),
    }
    actual = defaultdict(list)
    for index in range(manifest["splits"][split]["shards"]):
        with np.load(config.output / split / f"shard_{index:03d}.npz", allow_pickle=False) as archive:
            mask = archive["ep_id"] == episode["ep_id"]
            if mask.any():
                for name in (*expected, "nbrs_all"):
                    actual[name].append(archive[name][mask])
    for name, values in expected.items():
        np.testing.assert_array_equal(np.concatenate(actual[name]), values)
    observed_slots = expected["obs56"][:, 44:].reshape(-1, 3, 4)
    neighbors = np.concatenate(actual["nbrs_all"])
    matches = np.isclose(observed_slots[:, :, None, :], neighbors[:, None, :, :4],
                         atol=1e-6, rtol=0).all(axis=-1)
    relevant = neighbors[..., 5].astype(bool)
    assert np.all((matches & relevant[:, None, :]).any(axis=-1) | (observed_slots == 0).all(axis=-1))
    assert episode["expert_outcome"]["success"] == [
        status == Status.SUCCESS for _, status in sorted(replay.outcomes.items())
    ]
