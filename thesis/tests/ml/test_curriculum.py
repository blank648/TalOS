"""CUR-1 checks on D0 and small train-only datasets."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest

from ml.curriculum.batches import _episode_cuts, build_batch_plans


D0 = Path(__file__).resolve().parents[2] / "data" / "d0"
C1 = D0.parents[1] / "results" / "e1_baseline" / "summary.json"
BATCH_SEED = 42
CCR04_CAPS = (398, 401, 400)
CCR04_CHECKPOINTS = (360, 719, 1079, 1439, 1798, 2158, 2518, 2878, 3237, 3597)


@pytest.fixture(scope="module")
def d0_plans():
    return build_batch_plans(D0, batch_seed=BATCH_SEED)


def test_d0_batch_multiset_and_update_budget(d0_plans):
    assert d0_plans.keys() == {"Uniform", "Curriculum", "Anti"}
    reference = d0_plans["Curriculum"]
    phase1_end = reference.phase1_end_update
    batch_rows = reference.batches[:phase1_end]
    assert phase1_end == sum(reference.third_batch_counts)
    assert len(np.unique(batch_rows)) == batch_rows.size
    assert batch_rows.min() >= 0
    assert batch_rows.max() < reference.shard_offsets[-1]
    assert reference.dropped_frames == reference.shard_offsets[-1] - batch_rows.size
    assert 0 <= reference.dropped_frames <= 3 * 255

    expected_pass = sorted(row.tobytes() for row in batch_rows.astype("<i8"))
    expected_hash = sha256(b"".join(sorted(expected_pass * 3))).hexdigest()
    for plan in d0_plans.values():
        assert plan.batches.shape == (3 * phase1_end, 256)
        assert plan.phase1_end_update == phase1_end
        assert plan.total_updates == reference.total_updates == 3 * phase1_end
        assert plan.dropped_frames == reference.dropped_frames
        assert plan.batch_multiset_hash == expected_hash
        assert plan.batch_sequence_hash == sha256(plan.batches.astype("<i8").tobytes()).hexdigest()
        for epoch in np.split(plan.batches.astype("<i8"), 3):
            assert sorted(row.tobytes() for row in epoch) == expected_pass
    assert len({plan.batch_sequence_hash for plan in d0_plans.values()}) == 3


def test_d0_second_phase_repeats_bit_for_bit(d0_plans):
    reference = d0_plans["Curriculum"]
    end = reference.phase1_end_update
    first = reference.batches[end:2 * end].tobytes()
    for plan in d0_plans.values():
        assert plan.batches[end:].tobytes() == first * 2


def test_d0_phase1_order_and_difficulty(d0_plans):
    curriculum = d0_plans["Curriculum"]
    anti = d0_plans["Anti"]
    easy_count, medium_count, hard_count = curriculum.third_batch_counts
    easy, medium, hard = np.split(curriculum.batches[:curriculum.phase1_end_update],
                                  [easy_count, easy_count + medium_count])
    np.testing.assert_array_equal(anti.batches[:anti.phase1_end_update],
                                  np.concatenate((hard, medium, easy)))

    scores = []
    for path in curriculum.train_shards:
        with np.load(path, allow_pickle=False) as shard:
            scores.append(shard["C"])
    scores = np.concatenate(scores)
    easy_c, medium_c, hard_c = (scores[batch_rows].mean(axis=1, dtype=np.float64)
                              for batch_rows in (easy, medium, hard))
    assert easy_c.mean() < medium_c.mean() < hard_c.mean()

    anti_scores = scores[anti.batches[:anti.phase1_end_update]].mean(axis=1, dtype=np.float64)
    hard_c, medium_c, easy_c = np.split(anti_scores, [hard_count, hard_count + medium_count])
    assert hard_c.mean() > medium_c.mean() > easy_c.mean()


def test_d0_checkpoints_and_reproducibility(d0_plans):
    repeat = build_batch_plans(str(D0), batch_seed=BATCH_SEED)
    changed = build_batch_plans(D0, batch_seed=BATCH_SEED + 1)
    for name, plan in d0_plans.items():
        expected = tuple(round(k * plan.total_updates / 10) for k in range(1, 11))
        assert plan.checkpoint_updates == repeat[name].checkpoint_updates == expected
        assert len(set(expected)) == 10
        assert expected[-1] == plan.total_updates
        assert repeat[name].batches.tobytes() == plan.batches.tobytes()
        assert repeat[name].batch_multiset_hash == plan.batch_multiset_hash
        assert repeat[name].batch_sequence_hash == plan.batch_sequence_hash
        assert changed[name].batch_multiset_hash != plan.batch_multiset_hash


def test_uncapped_d0_matches_c1():
    runs = json.loads(C1.read_text(encoding="utf-8"))["runs"]
    for seed in sorted({run["seed"] for run in runs}):
        plans = build_batch_plans(D0, batch_seed=seed)
        for run in (row for row in runs if row["seed"] == seed):
            plan = plans[run["regime"]]
            assert plan.omitted_batches == (0, 0, 0)
            assert plan.dropped_frames == run["dropped_frames"]
            assert plan.phase1_end_update == run["phase1_end_update"]
            assert plan.total_updates == run["U"]
            assert plan.checkpoint_updates == tuple(run["checkpoints"])
            assert plan.batch_multiset_hash == run["batch_multiset_hash"]
            assert plan.batch_sequence_hash == run["batch_sequence_hash"]


def _assert_ccr04_plans(plans, uncapped):
    counts = uncapped.third_batch_counts
    uncapped_thirds = np.split(uncapped.batches[:uncapped.phase1_end_update], np.cumsum(counts)[:2])
    easy, medium, hard = (third[:cap] for third, cap in zip(uncapped_thirds, CCR04_CAPS))
    fixed = np.concatenate((easy, medium, hard))
    reverse = np.concatenate((hard, medium, easy))
    np.testing.assert_array_equal(plans["Curriculum"].batches[:1199], fixed)
    np.testing.assert_array_equal(plans["Anti"].batches[:1199], reverse)

    sorted_batches = sorted(row.tobytes() for row in fixed.astype("<i8"))
    multiset_hash = sha256(b"".join(batch * 3 for batch in sorted_batches)).hexdigest()
    common = plans["Curriculum"].batches[1199:2398].tobytes()
    for plan in plans.values():
        assert plan.third_batch_counts == CCR04_CAPS
        assert plan.omitted_batches == tuple(count - cap for count, cap in zip(counts, CCR04_CAPS))
        assert plan.dropped_frames == uncapped.dropped_frames
        assert plan.total_updates == 3597
        assert plan.phase1_end_update == 1199
        assert plan.checkpoint_updates == CCR04_CHECKPOINTS
        assert plan.batches[1199:].tobytes() == common * 2
        assert plan.batch_multiset_hash == multiset_hash
        assert plan.batch_sequence_hash == sha256(plan.batches.astype("<i8").tobytes()).hexdigest()
        for epoch in np.split(plan.batches.astype("<i8"), 3):
            assert sorted(row.tobytes() for row in epoch) == sorted_batches


def test_ccr04_caps_on_d0(d0_plans):
    plans = build_batch_plans(D0, batch_seed=BATCH_SEED, max_third_batches=CCR04_CAPS)
    _assert_ccr04_plans(plans, d0_plans["Curriculum"])
    assert all(omitted > 0 for omitted in plans["Curriculum"].omitted_batches)


def _write_train_dataset(root, episodes, shard_cut):
    records = [dict(ep_id=ep_id, C=score, n_frames=count, split="train")
               for ep_id, score, count in episodes]
    records.extend({"split": split} for split in ("val", "test", "heldout_n10"))
    (root / "episodes.jsonl").write_text(
        "".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8"
    )
    frames = np.repeat(np.array([row[0] for row in episodes], dtype=np.int32),
                       [row[2] for row in episodes])
    train = root / "train"
    train.mkdir()
    np.savez(train / "shard_001.npz", ep_id=frames[shard_cut:])
    np.savez(train / "shard_000.npz", ep_id=frames[:shard_cut])
    return frames


def test_ccr04_caps_on_d1_fixture(tmp_path):
    counts = [398 * 256 + 3, 401 * 256 + 100, 400 * 256 + 81]
    _write_train_dataset(tmp_path, [(0, 0.0, counts[0]), (1, 0.5, counts[1]), (2, 1.0, counts[2])],
                         shard_cut=150_000)
    uncapped = build_batch_plans(tmp_path, batch_seed=0)
    plans = build_batch_plans(tmp_path, batch_seed=0, max_third_batches=CCR04_CAPS)
    _assert_ccr04_plans(plans, uncapped["Curriculum"])
    for regime, plan in plans.items():
        assert plan.shard_offsets[-1] == 307_128
        assert plan.dropped_frames == 184
        assert plan.omitted_batches == (0, 0, 0)
        assert plan.batches.tobytes() == uncapped[regime].batches.tobytes()
        assert plan.batch_sequence_hash == uncapped[regime].batch_sequence_hash
    with pytest.raises(ValueError, match="below requested"):
        build_batch_plans(tmp_path, batch_seed=0, max_third_batches=(399, 401, 400))


@pytest.mark.parametrize("frame_counts", [
    [512, 768, 768, 512],
    [3, 4, 5],
    [1, 5, 2, 3],
    [1, 1, 1, 1],
    [101, 1, 1, 1, 1],
    [1, 1, 101, 1, 1],
    [1, 1, 1, 1, 101],
    [70, 470, 80, 520, 50, 390, 120],
])
def test_episode_cuts_minimize_spread_within_one_episode(frame_counts):
    total = sum(frame_counts)

    def score(cuts):
        i, j = cuts
        thirds = (sum(frame_counts[:i]), sum(frame_counts[i:j]), sum(frame_counts[j:]))
        return max(thirds) - min(thirds), sum(abs(3 * frames - total) for frames in thirds), cuts

    cuts = _episode_cuts(frame_counts)
    assert score(cuts)[0] <= max(frame_counts)
    assert cuts == min(combinations(range(1, len(frame_counts)), 2), key=score)


def test_whole_episode_boundaries_and_train_only(tmp_path, monkeypatch):
    # Targets are 566.67 and 1133.33 frames. Whole-episode cuts are 540 and 1140.
    # Episodes 20 and 30 tie on C and fall on opposite sides of the first cut.
    episodes = [(70, 0.9, 120), (30, 0.3, 80), (60, 0.8, 390), (10, 0.1, 70),
                (40, 0.5, 520), (20, 0.3, 470), (50, 0.7, 50)]
    frames = _write_train_dataset(tmp_path, episodes, shard_cut=777)
    original_glob = Path.glob
    original_load = np.load

    def train_glob(path, pattern):
        assert path == tmp_path / "train"
        return original_glob(path, pattern)

    def train_load(path, **kwargs):
        assert path.parent == tmp_path / "train"
        return original_load(path, **kwargs)

    monkeypatch.setattr(Path, "glob", train_glob)
    monkeypatch.setattr(np, "load", train_load)
    plan = build_batch_plans(tmp_path, batch_seed=9)["Curriculum"]
    assert plan.train_shards == (tmp_path / "train" / "shard_000.npz",
                                 tmp_path / "train" / "shard_001.npz")
    assert plan.shard_offsets == (0, 777, 1700)
    assert plan.third_batch_counts == (2, 2, 2)
    assert plan.dropped_frames == 28 + 88 + 48
    for batch_rows, allowed_ids in zip(np.split(plan.batches[:6], 3),
                                       ({10, 20}, {30, 40}, {50, 60, 70})):
        assert set(frames[batch_rows].flat) == allowed_ids


@pytest.mark.parametrize("batch_seed", range(8))
def test_small_plans_keep_same_batches_and_checkpoints(tmp_path, batch_seed):
    _write_train_dataset(tmp_path, [(0, 0.0, 256), (1, 0.5, 256), (2, 1.0, 512)], shard_cut=600)
    plans = build_batch_plans(tmp_path, batch_seed=batch_seed)
    assert plans["Curriculum"].batch_sequence_hash != plans["Anti"].batch_sequence_hash
    assert len({plan.batch_multiset_hash for plan in plans.values()}) == 1
    assert plans["Uniform"].checkpoint_updates == (1, 2, 4, 5, 6, 7, 8, 10, 11, 12)


def test_uniform_keeps_first_draw_when_it_matches_curriculum(tmp_path):
    _write_train_dataset(tmp_path, [(0, 0.0, 256), (1, 0.5, 256), (2, 1.0, 512)], shard_cut=600)
    plans = build_batch_plans(tmp_path, batch_seed=9)
    # At seed 9 the first Uniform draw orders the four batches as (0, 1, 2, 3).
    np.testing.assert_array_equal(plans["Uniform"].batches[:4], plans["Curriculum"].batches[:4])


@pytest.mark.parametrize(("counts", "message"), [
    ((256, 256, 256), "ten distinct CUR-1 checkpoints"),
    ((1024, 1, 1), "batches from at least two difficulty thirds"),
])
def test_rejects_train_data_that_cannot_produce_three_plans(tmp_path, counts, message):
    episodes = [(0, 0.0, counts[0]), (1, 0.5, counts[1]), (2, 1.0, counts[2])]
    _write_train_dataset(tmp_path, episodes, shard_cut=600)
    with pytest.raises(ValueError, match=message):
        build_batch_plans(tmp_path, batch_seed=0)


def test_rejects_frames_from_an_unknown_train_episode(tmp_path):
    episodes = [(0, 0.0, 256), (1, 0.5, 256), (2, 1.0, 512)]
    frames = _write_train_dataset(tmp_path, episodes, shard_cut=600)
    frames[-1] = 999
    np.savez(tmp_path / "train" / "shard_001.npz", ep_id=frames[600:])
    with pytest.raises(ValueError, match="train shard episode IDs or frame counts disagree"):
        build_batch_plans(tmp_path, batch_seed=0)
