"""Collect and publish the preregistered D3/train expert dataset."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, flock
from itertools import pairwise
import json
import os

import numpy as np
import yaml

from sim2d.collector_d3 import DELTA_MAX, V_MAX, run_expert
from sim2d.dart import SIGMA_DELTA_RAD, WINDOW_TICKS
from sim2d.scenario import seed_ranges
from sim2d.scenarios_d3 import FLEET_SIZES, INTERVAL_WIDTH, TOPOLOGIES, candidate_seed, sample_scenario
from sim2d.topo_scenarios import CCR07_BASES
from tools.dod import (
    CCR08_QUOTAS, _ccr08_audit_attempts, _ccr08_historical_ids, check_ccr08_collection_ready, git,
)

from .generate import _ShardWriter, _write_json
from .record_d3 import TrajectoryRecorder
from .schema import OBS_VERSION, THESIS, file_sha256


CONFIG = THESIS / "configs/dataset_d3.yaml"
MASKED_OBS_INDICES = (3,)
OBS_TRANSFORM_VERSION = "zscore-mask-v1"
SELECTION_BIAS = "Successful DART collection conditions the training distribution on recoverable expert trajectories."


class CollectionStopped(RuntimeError):
    """A preregistered collection gate prevented publication."""

    def __init__(self, gate, topology, n_agents, counter, detail):
        self.evidence = dict(gate=gate, topology=topology, N=n_agents, counts=dict(counter), detail=detail)
        super().__init__(f"{gate} failed in {topology}/N={n_agents}: {detail} ({dict(counter)})")


def validate_config(config):
    bases = config["seed_bases"]
    if tuple(bases) != TOPOLOGIES or any(type(base) is not int for base in bases.values()):
        raise ValueError("D3 requires three ordered integer seed bases")
    starts = sorted([*bases.values(), *CCR07_BASES.values(), *(seeds.start for seeds in seed_ranges().values())])
    if any(first + INTERVAL_WIDTH > second for first, second in pairwise(starts)):
        raise ValueError("D3 and historical seed intervals must be disjoint")
    if (
        config["dataset_id"] != "D3" or config["split"] != "train" or config["quotas"] != CCR08_QUOTAS
        or config["max_attempts"] != 128 or config["candidate_cap_multiplier"] != 3
        or not 1 <= config["frames_per_shard"] <= 50_000
        or (config["sigma_delta_rad"], config["window_ticks"]) != (SIGMA_DELTA_RAD, WINDOW_TICKS)
        or tuple(config["masked_obs_indices"]) != MASKED_OBS_INDICES
        or config["obs_transform_version"] != OBS_TRANSFORM_VERSION
    ):
        raise ValueError("D3 configuration differs from the preregistration")


def _rejection_reason(rollout, stage):
    flags = rollout.primary
    reasons = [reason for reason, active in (
        ("inadmissible", not rollout.admitted), ("collision", flags.collision),
        ("deadlock", flags.deadlock), ("timeout", flags.timeout),
    ) if active]
    return stage + "_" + "+".join(reasons or ["unsuccessful"])


def _attempt(job):
    topology, n_agents, seed = job
    scenario = sample_scenario(topology, seed, n_agents)
    nominal = run_expert(scenario)
    attempt = dict(topology=topology, N=n_agents, seed=seed, ep_id=seed, nominal=nominal.log(),
                   dart=None, accepted=False, reason=None)
    if not nominal.admitted or not nominal.primary.physical_success:
        attempt["reason"] = _rejection_reason(nominal, "nominal")
        return attempt, None, None

    recorder = TrajectoryRecorder(scenario)
    dart = run_expert(scenario, dart=True, capture_scans=recorder.capture_scans, capture_step=recorder.capture_step)
    if dart.initial_state_sha256 != nominal.initial_state_sha256:
        raise ValueError(f"DART initial state differs from nominal at seed {seed}")
    attempt["dart"] = dart.log()
    if not dart.admitted or not dart.primary.physical_success:
        attempt["reason"] = _rejection_reason(dart, "dart")
        return attempt, None, None

    arrays = recorder.arrays()
    frames = len(arrays["tick"])
    if frames == 0:
        raise ValueError(f"Successful DART episode {seed} has no retained frames")
    attempt["accepted"] = True
    episode = dict(topology=topology, N=n_agents, seed=seed, ep_id=seed, split="train",
                   start_delay=[agent.start_delay for agent in scenario.agents], n_frames=frames)
    return attempt, episode, arrays


def collect_cell(topology, n_agents, base, quota, max_attempts, candidate_cap, historical, workers, run_batch):
    """Issue only legal candidates, in order, and stop at the first irrevocable gate failure."""
    counter = Counter(candidates=0, accepted=0, since_acceptance=0, dart_rejected=0)
    while counter["accepted"] < quota:
        count = min(workers, quota - counter["accepted"], max_attempts - counter["since_acceptance"],
                    candidate_cap - counter["candidates"], quota + 1 - counter["dart_rejected"])
        start = counter["candidates"]
        jobs = [(topology, n_agents, candidate_seed(base, n_agents, i)) for i in range(start, start + count)]
        if any(seed in historical for _, _, seed in jobs):
            raise ValueError(f"Historical seed overlap in D3 candidates for {topology}/N={n_agents}")
        for (topo, n, seed), (attempt, episode, arrays) in zip(jobs, run_batch(jobs), strict=True):
            if (attempt["topology"], attempt["N"], attempt["seed"], attempt["ep_id"]) != (topo, n, seed, seed):
                raise ValueError(f"Unexpected result for D3 candidate {seed}")
            counter["candidates"] += 1
            counter["since_acceptance"] += 1
            if attempt["accepted"]:
                counter["accepted"] += 1
                counter["since_acceptance"] = 0
            elif attempt["dart"] is not None:
                counter["dart_rejected"] += 1
            yield attempt, episode, arrays
            if attempt["accepted"] and any(attempt["dart"][flag] for flag in ("collision", "deadlock", "timeout")):
                raise CollectionStopped("G5", topology, n_agents, counter, "accepted DART episode has a physical failure")
            if counter["accepted"] == quota:
                break
            if counter["since_acceptance"] == max_attempts or counter["candidates"] == candidate_cap:
                raise CollectionStopped("G4", topology, n_agents, counter, "candidate limit reached before quota")
            if counter["dart_rejected"] > quota:
                raise CollectionStopped("G5", topology, n_agents, counter, "final DART rejection rate would exceed 50%")


def transform_obs(obs56, norm):
    """Apply the D3 z-score and speed mask while retaining measured forward speed."""
    std = np.asarray(norm["std"])
    z = (obs56 - np.asarray(norm["mean"])) / np.where(std == 0, 1, std)
    z[..., list(MASKED_OBS_INDICES)] = 0.0
    return z


def _build(root, config, config_sha256, provenance, historical, workers):
    writer = _ShardWriter(root, "train", config["frames_per_shard"])
    attempts = []
    with (root / "attempts.jsonl").open("x", encoding="utf-8") as attempt_log, (
        root / "episodes.jsonl"
    ).open("x", encoding="utf-8") as episode_log, ProcessPoolExecutor(max_workers=workers) as pool:
        for topology in TOPOLOGIES:
            for n_agents in FLEET_SIZES:
                quota = config["quotas"][n_agents]
                start = len(attempts)
                before = writer.frames
                for attempt, episode, arrays in collect_cell(
                    topology, n_agents, config["seed_bases"][topology], quota, config["max_attempts"],
                    config["candidate_cap_multiplier"] * quota, historical, workers,
                    lambda jobs: pool.map(_attempt, jobs),
                ):
                    attempts.append(attempt)
                    attempt_log.write(json.dumps(attempt, allow_nan=False) + "\n")
                    if episode is not None:
                        writer.append(arrays)
                        episode_log.write(json.dumps(episode, allow_nan=False) + "\n")
                print(f"{topology}/N={n_agents}: {quota}/{len(attempts) - start} accepted, "
                      f"{writer.frames - before} retained frames", flush=True)

    accepted, rates = _ccr08_audit_attempts(attempts, config["seed_bases"])
    writer.flush()
    norm = writer.normalization()
    # DATA-1's writer uses the same canonical float64 moments as the D3 auditor.
    norm["std"] = np.where(np.asarray(norm["std"]) == 0, 1.0, norm["std"]).tolist()
    norm.update(v_max=V_MAX, delta_max=DELTA_MAX, obs_transform_version=OBS_TRANSFORM_VERSION,
                masked_obs_indices=list(MASKED_OBS_INDICES))
    _write_json(root / "norm.json", norm)
    files = sorted(path for path in root.rglob("*") if path.is_file())
    _write_json(root / "manifest.json", dict(
        dataset_id="D3", provenance=provenance, config_sha256=config_sha256, obs_version=OBS_VERSION,
        sigma_delta_rad=SIGMA_DELTA_RAD, window_ticks=WINDOW_TICKS, cell_rates=rates,
        obs_transform_version=OBS_TRANSFORM_VERSION, masked_obs_indices=list(MASKED_OBS_INDICES),
        selection_bias=SELECTION_BIAS,
        splits=dict(train=dict(episodes=len(accepted), frames=writer.frames, shards=writer.shards)),
        file_sha256={path.relative_to(root).as_posix(): file_sha256(path) for path in files},
    ))


def generate(workers):
    if workers < 1:
        raise ValueError("D3 requires at least one worker")
    data = THESIS / "data"
    root = data / "d3"
    lock = os.open(data, os.O_RDONLY)
    try:
        flock(lock, LOCK_EX)
        if git("status", "--porcelain"):
            raise ValueError("Official D3 collection requires a clean execution commit")
        provenance = check_ccr08_collection_ready()
        config = yaml.safe_load(CONFIG.read_bytes())
        validate_config(config)
        historical = _ccr08_historical_ids()
        root.mkdir()
        try:
            _build(root, config, file_sha256(CONFIG), provenance, historical, workers)
        except CollectionStopped as error:
            _write_json(root / "failure.json", error.evidence)
            raise
    finally:
        os.close(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    generate(parser.parse_args().workers)
