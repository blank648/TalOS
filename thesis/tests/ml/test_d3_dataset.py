"""Verify D3 seed isolation, DART frame alignment, deterministic replay and collection gates."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pytest
import yaml

from ml.dataset.generate import _ShardWriter, phase_for_agent
from ml.dataset.generate_d3 import CONFIG, CollectionStopped, _attempt, collect_cell, transform_obs, validate_config
from ml.dataset.record_d3 import TrajectoryRecorder
from ml.dataset.schema import SHARD_FIELDS, file_sha256
from sim2d.collector_d3 import run_expert
from sim2d.scenarios_d3 import FLEET_SIZES, TOPOLOGIES, candidate_seed, sample_scenario
from sim2d.vehicle import Command, VehicleState
from tools.dod import _ccr08_historical_ids


def test_seed_config_and_all_historical_candidate_id_sources():
    config = yaml.safe_load(CONFIG.read_bytes())
    validate_config(config)
    assert tuple(config["seed_bases"].values()) == (13_000_000, 14_000_000, 15_000_000)
    assert config["quotas"] == {1: 350, 2: 120, 3: 84, 4: 49, 5: 46}
    assert sum(config["quotas"].values()) * len(TOPOLOGIES) == 1947
    historical = _ccr08_historical_ids()
    generated = {
        candidate_seed(config["seed_bases"][topology], n, index)
        for topology, n in product(TOPOLOGIES, FLEET_SIZES)
        for index in range(3 * config["quotas"][n])
    }
    assert len(generated) == 3 * 1947
    assert generated.isdisjoint(historical)
    assert candidate_seed(13_000_000, 5, 199_999) == 13_999_999
    with pytest.raises(ValueError):
        candidate_seed(13_000_000, 5, 200_000)


def test_equal_start_delay_and_previous_actual_controls():
    from dataclasses import replace

    scenario = sample_scenario("topo_4way", 126, 1)
    tick = phase_for_agent(126, 0) + 5
    scenario = replace(scenario, agents=(replace(scenario.agents[0], start_delay=tick * 0.02),))
    recorder = TrajectoryRecorder(scenario)
    state = VehicleState(v_act=0.11, u_prev=Command(0.42, -0.07))
    recorder.capture_scans({0: np.full(360, 3.5)}, {0: state}, {0: 1})
    obs = np.zeros(56)
    target = Command(0.2, 0.03)
    recorder.capture_step(tick - 5, 0, state, obs, target)
    recorder.capture_step(tick, 0, state, obs, target)
    recorder.capture_step(tick + 1, 0, state, obs, target)
    arrays = recorder.arrays()
    assert arrays["tick"].tolist() == [tick]
    np.testing.assert_array_equal(arrays["obs56"][0, 3:5], np.float32([0.11, -0.07]))
    np.testing.assert_array_equal(arrays["act"][0], np.float32(target))
    assert (arrays["scan360"] == 3500).all()
    assert np.count_nonzero(arrays["nbrs_all"]) == 0
    assert obs[3] == obs[4] == 0.0


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_dart_replays_identical_state_and_phase_filtered_frames(topology):
    scenario = sample_scenario(topology, 126, 1)
    recorder = TrajectoryRecorder(scenario)
    nominal = run_expert(scenario)
    dart = run_expert(scenario, dart=True, capture_scans=recorder.capture_scans, capture_step=recorder.capture_step)
    assert nominal.admitted and nominal.primary.physical_success
    assert dart.admitted and dart.primary.physical_success
    assert nominal.initial_state_sha256 == dart.initial_state_sha256
    arrays = recorder.arrays()
    phase = phase_for_agent(scenario.episode_seed, 0)
    end = round(dart.primary.finish_time / 0.02)
    expected_ticks = [tick for tick in range(end)
                      if tick % 5 == phase and tick * 0.02 >= scenario.agents[0].start_delay]
    assert arrays["tick"].tolist() == expected_ticks
    assert arrays["obs56"].shape == (len(expected_ticks), 56)
    assert set(arrays) == set(SHARD_FIELDS)
    assert all(arrays[name].dtype == dtype and arrays[name].shape[1:] == shape
               for name, (dtype, shape) in SHARD_FIELDS.items())


def test_worker_count_independent_logs_and_shard_bytes(tmp_path):
    jobs = [(topology, 1, 126) for topology in TOPOLOGIES]
    serial = [_attempt(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=2) as pool:
        parallel = list(pool.map(_attempt, jobs))
    digests = []
    for name, results in (("serial", serial), ("parallel", parallel)):
        root = tmp_path / name
        root.mkdir()
        writer = _ShardWriter(root, "train", 100)
        for (attempt, episode, arrays), (expected_attempt, expected_episode, expected_arrays) in zip(
            results, serial, strict=True
        ):
            assert attempt["accepted"]
            assert (attempt, episode) == (expected_attempt, expected_episode)
            for key in SHARD_FIELDS:
                np.testing.assert_array_equal(arrays[key], expected_arrays[key])
            writer.append(arrays)
        writer.flush()
        digests.append([file_sha256(path) for path in sorted(root.glob("train/*.npz"))])
    assert digests[0] == digests[1]


def test_zscore_masks_actual_speed_and_preserves_measured_forward_speed():
    obs = np.arange(56, dtype=np.float64) + 1
    std = np.full(56, 2.0)
    std[4] = 0.0
    output = transform_obs(obs, dict(mean=np.zeros(56), std=std))
    assert output[0] == 0.5
    assert output[3] == 0.0
    assert output[4] == 5.0
    assert output[5] == 3.0


@pytest.mark.parametrize(("results", "quota", "attempts", "cap", "gate", "tried"), [
    ("nnna", 1, 3, 6, "G4", 3),
    ("annnna", 2, 8, 5, "G4", 5),
    ("ddda", 2, 8, 6, "G5", 3),
    ("xaaa", 2, 8, 6, "G5", 1),
])
def test_collection_stops_and_keeps_gate_evidence(results, quota, attempts, cap, gate, tried):
    pending = iter(results)
    issued = []
    evidence = []

    def batch(jobs):
        issued.extend(seed for _, _, seed in jobs)
        for topology, n, seed in jobs:
            status = next(pending)
            dart = None if status == "n" else dict(collision=status == "x", timeout=False, deadlock=False)
            yield dict(topology=topology, N=n, seed=seed, ep_id=seed, accepted=status in "ax", dart=dart), None, None

    with pytest.raises(CollectionStopped) as caught:
        for attempt, _, _ in collect_cell("topo_3way", 1, 13_000_000, quota, attempts, cap, set(), 1, batch):
            evidence.append(attempt["seed"])
    assert caught.value.evidence["gate"] == gate
    assert issued == evidence == [13_000_000 + 5 * i for i in range(tried)]
