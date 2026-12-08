"""Replay the frozen N=5 E1-v2 final policies and diagnose first admission failures."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import repeat
import json
from math import dist
from multiprocessing import get_context
from pathlib import Path
from statistics import median

import torch
import yaml

from ml.dataset.schema import file_sha256
from ml.eval.rollout import _fixed_policy
from ml.models.policy import OBS_TRANSFORM_VERSION, load_norm
from sim2d.collision import footprint_from_base, obb_intersects_segment
from sim2d.params import CONFIG_DIR, load_vehicle_params
from sim2d.scenario import sample_scenario
from sim2d.sim import Status, run_episode
from sim2d.world import Pose, World

THESIS = Path(__file__).resolve().parents[2]
RUNS = THESIS / "runs/e1_v2"
OUTPUT = THESIS / "results/c3_admissibility"
REGIMES = ("Uniform", "Curriculum")
METRICS = ("physical_success", "admissibility_violation")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pose(state):
    return Pose(state.x, state.y, state.theta)


def scan_traffic(result, tick):
    # Successful agents leave traffic. Collided agents remain at their final pose.
    poses = {}
    for frame in result.ticks[:tick]:
        for step in frame.agents:
            if step.status == Status.COLLIDED:
                poses[step.agent_id] = pose(step.next_state)
    poses.update({s.agent_id: pose(s.state) for s in result.ticks[tick].agents})
    return poses


def geometry(result, failure, step):
    world = World(result.scenario.quadrant)
    poses = scan_traffic(result, step.scan_tick)
    boxes = {i: footprint_from_base(p, world.vehicle) for i, p in poses.items()}
    laser = world.laser_pose(poses[failure.agent_id])
    missing = []
    for head in failure.missing_heads:
        center = boxes[head][:2]
        ray = (*laser[:2], *center)
        blockers = [i for i, box in boxes.items() if i not in (failure.agent_id, head)
                    and obb_intersects_segment(box, ray)]
        distance = dist(boxes[failure.agent_id][:2], center)
        missing.append(dict(agent_id=head, distance_m=distance, outside_range=distance > world.r_max,
                            blocking_agent_ids=blockers))
    return dict(scan_tick=step.scan_tick, ego_intersects_z1=world.intersects_z1(pose(step.state)),
                missing_head_geometry=missing)


def replay(seed, path, digest, horizon, reference):
    result = run_episode(sample_scenario(seed, 5), _fixed_policy(path, digest))
    failure = result.admission_failure
    flags = dict(physical_success=result.success, admissibility_violation=failure is not None)
    if any(flags[k] != reference[k] for k in METRICS) or result.first_contact != reference["first_contact"]:
        raise ValueError(f"Episode mismatch: {path}, {seed}")
    row = dict(seed=seed, **flags)
    if failure is None:
        return row
    if failure.missing_heads:
        cause = "missing_neighbors_only" if failure.landmark_visible else "both"
    else:
        if failure.landmark_visible:
            raise ValueError("Admission failure without a violated condition")
        cause = "landmark_not_visible_only"
    contact = next((frame.tick for frame in result.ticks
                    if any(s.status == Status.COLLIDED for s in frame.agents)), None)
    if (contact is None) != (result.first_contact is None):
        raise ValueError("Inconsistent first contact")
    relation = "none"
    if contact is not None:
        relation = "same" if contact == failure.tick else "before" if contact < failure.tick else "after"
    step = next(s for s in result.ticks[failure.tick].agents if s.agent_id == failure.agent_id)
    row["failure"] = dict(**asdict(failure), cause=cause, missing_count=len(failure.missing_heads),
                          tick_fraction=failure.tick / horizon, first_contact=result.first_contact,
                          contact_tick=contact, contact_relative_to_failure=relation,
                          **geometry(result, failure, step))
    return row


def aggregate(rows):
    failures = [r["failure"] for r in rows if r["admissibility_violation"]]
    heads = [h for f in failures for h in f["missing_head_geometry"]]
    ticks = sorted(f["tick"] for f in failures)
    return dict(episodes=len(rows), successes=sum(r["physical_success"] for r in rows),
                violations=len(failures), causes=Counter(f["cause"] for f in failures),
                contact=Counter(f["contact_relative_to_failure"] for f in failures),
                no_contact_successes=sum(r["physical_success"] and r["failure"]["first_contact"] is None
                                         for r in rows if r["admissibility_violation"]),
                ticks_min_median_max=[min(ticks), median(ticks), max(ticks)] if ticks else [],
                horizon_thirds=Counter(int(f["tick_fraction"] * 3) for f in failures),
                ego_in_z1=sum(f["ego_intersects_z1"] for f in failures),
                missing_counts=Counter(f["missing_count"] for f in failures),
                missing_heads=len(heads), blocked=sum(bool(h["blocking_agent_ids"]) for h in heads),
                outside_range=sum(h["outside_range"] for h in heads))


def run(workers):
    lot = Path(__file__).with_name("ccr05_scenarios.json")
    seeds, = [b["seeds"] for b in read(lot)["lists"] if (b["split"], b["N"]) == ("rollout_eval", 5)]
    if len(seeds) != 50 or len(set(seeds)) != 50:
        raise ValueError("Expected 50 distinct scenarios")
    training = read(RUNS / "training.json")["runs"]
    reference_path = THESIS / "results/e1_v2/summary.json"
    reference = read(reference_path)
    if file_sha256(lot) != reference["provenance"]["scenarios_sha256"]:
        raise ValueError("Scenario input differs from E1-v2")
    dataset = THESIS / "data/d2"
    norm_path = dataset / "norm.json"
    if file_sha256(norm_path) != read(dataset / "manifest.json")["file_sha256"]["norm.json"]:
        raise ValueError("Normalization differs from the frozen D2 manifest")
    norm = load_norm(norm_path)
    sim = yaml.safe_load((CONFIG_DIR / "sim.yaml").read_text())
    seconds = sim["T_max_base"] + 5 * sim["T_max_per_agent"]
    horizon = round(seconds / load_vehicle_params().dt)
    blocks = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for regime in REGIMES:
            for seed in range(5):
                row, = [r for r in training if (r["regime"], r["seed"]) == (regime, seed)]
                path = RUNS / row["checkpoint_paths"]["3603"]
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                expected = dict(regime=regime, seed=seed, update=3603, masked_obs_indices=(3,),
                                norm=norm, obs_transform_version=OBS_TRANSFORM_VERSION)
                if any(ckpt[k] != v for k, v in expected.items()):
                    raise ValueError(f"Unexpected checkpoint metadata: {path}")
                ref, = [b for b in reference["evaluations"] if
                        (b["split"], b["regime"], b["policy_seed"], b["update"]) ==
                        ("rollout_eval", regime, seed, 3603)]
                episodes = [e for e in ref["episodes"] if e["n_agents"] == 5]
                if [e["seed"] for e in episodes] != seeds:
                    raise ValueError("Reference lot differs")
                digest = file_sha256(path)
                rows = list(pool.map(replay, seeds, repeat(path), repeat(digest), repeat(horizon), episodes))
                rates = {k: sum(r[k] for r in rows) / len(rows) for k in METRICS}
                if any(rates[k] != ref["by_n"]["5"][k] for k in METRICS):
                    raise ValueError(f"Rate mismatch: {regime}, {seed}")
                blocks.append(dict(regime=regime, policy_seed=seed, checkpoint=str(path.relative_to(THESIS)),
                                   checkpoint_sha256=digest, verified_rates=rates, episodes=rows))
                print(f"{regime} {seed}: {rates}", flush=True)
    by_regime = {g: aggregate([r for b in blocks if b["regime"] == g for r in b["episodes"]])
                 for g in REGIMES}
    total = aggregate([r for b in blocks for r in b["episodes"]])
    summary = dict(split="rollout_eval", n_agents=5, update=3603, masked_obs_indices=[3],
                   dart_noise=False, horizon_ticks=horizon, horizon_seconds=seconds,
                   reference_sha256=file_sha256(reference_path), norm_sha256=file_sha256(norm_path),
                   scenarios_sha256=file_sha256(lot), by_regime=by_regime, total=total, policies=blocks)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
