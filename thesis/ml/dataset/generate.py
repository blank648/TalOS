"""Generate the expert D0 dataset with deterministic, process-parallel rollouts."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from fcntl import LOCK_EX, flock
from math import cos, hypot, sin
import os
from pathlib import Path
import json
from subprocess import check_output
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import talos_py
import yaml

from sim2d.collision import OBB, footprint_from_base
from sim2d.scenario import seed_ranges
from sim2d.sim import EpisodeResult, Status, run_admitted_episode
from sim2d.vehicle import VehicleState
from sim2d.world import OUTWARD, World

from .difficulty import score_difficulty
from .schema import (
    DELTA_MAX, FRAME_STRIDE, GENERATOR_VERSION, MIN_TRAIN_FRAMES, OBS_VERSION,
    SHARD_FIELDS, SPLIT_FLEETS, THESIS, V_MAX, DatasetConfig, dataset_files,
    difficulty_statistics, file_sha256, load_config, verify_dataset,
)


_EPISODES_PER_JOB = 4


def phase_for_agent(seed: int, agent_id: int) -> int:
    """Give each agent a uniform phase, stratified over groups of five agents."""
    group, offset = divmod(agent_id, FRAME_STRIDE)
    phases = np.random.default_rng([seed, group, 0xD0]).permutation(FRAME_STRIDE)
    return int(phases[offset])


def _lane(box: OBB, world: World) -> tuple[str, str, float, bool]:
    """Project a chassis onto an OBS-1 lane, including the exit footprint test."""
    c, s = cos(box.yaw), sin(box.yaw)
    for arm, (dx, dy) in OUTWARD.items():
        along = dx * box.cx + dy * box.cy
        if along < world.b:
            continue
        right, forward = dy * box.cx - dx * box.cy, dx * c + dy * s
        if -world.w <= right <= 0 and forward < -1e-12:
            return "inbound", arm, along, False
        if 0 <= right <= world.w and forward > 1e-12:
            rear_extent = (box.length * forward + box.width * abs(dy * c - dx * s)) / 2
            return "outbound", arm, along, along - rear_extent > world.b + 1e-12
    return "", "", 0.0, False


def _neighbor_frames(
    traffic: dict[int, VehicleState], ego_ids: list[int], ranks: dict[int, int], world: World,
) -> dict[int, np.ndarray]:
    """Use OBS-1 geometry at scan time and retain candidates beyond its three slots."""
    traffic_ids = sorted(traffic)
    boxes = {i: footprint_from_base((s.x, s.y, s.theta), world.vehicle)
             for i, s in traffic.items()}
    velocities = {i: (s.v_act * cos(s.theta), s.v_act * sin(s.theta))
                  for i, s in traffic.items()}
    lanes = {i: _lane(box, world) for i, box in boxes.items()}
    lane_members: dict[tuple[str, str], list[tuple[float, int]]] = {}
    for i, (kind, arm, along, _) in lanes.items():
        lane_members.setdefault((kind, arm), []).append((along, i))
    for members in lane_members.values():
        members.sort()

    frames = {}
    for ego_id in ego_ids:
        ego = traffic[ego_id]
        ego_box = boxes[ego_id]
        vx, vy = velocities[ego_id]
        c, s = cos(ego.theta), sin(ego.theta)
        kind, arm, along, _ = lanes[ego_id]
        members = lane_members[kind, arm]
        leader = None
        if kind == "inbound":
            leader = next((i for position, i in reversed(members) if position < along), None)
        elif kind == "outbound":
            leader = next((i for position, i in members if position > along), None)

        rows = np.zeros((9, 6), dtype=np.float32)
        other_ids = [i for i in traffic_ids if i != ego_id]
        for slot, i in enumerate(other_ids):
            box = boxes[i]
            dx, dy = box.cx - ego.x, box.cy - ego.y
            dvx, dvy = velocities[i][0] - vx, velocities[i][1] - vy
            other_kind, other_arm, _, exited = lanes[i]
            head = lane_members[other_kind, other_arm][0][1]
            relevant = (
                hypot(box.cx - ego_box.cx, box.cy - ego_box.cy) <= 6.0
                and (other_kind != "inbound" or i == head or i == leader)
                and (not exited or i == leader)
            )
            rows[slot] = (c * dx + s * dy, -s * dx + c * dy,
                          c * dvx + s * dvy, -s * dvx + c * dvy, ranks[i], relevant)
        frames[ego_id] = rows
    return frames


def _encode_episode(result: EpisodeResult, split: str) -> tuple[dict, dict[str, np.ndarray]]:
    scenario = result.scenario
    seed = scenario.episode_seed
    specs = sorted(scenario.agents, key=lambda spec: spec.agent_id)
    world = World(scenario.quadrant)
    score = score_difficulty(scenario, world)
    ranks = {spec.agent_id: world.rank(spec.entry) for spec in specs}
    phases = {i: phase_for_agent(seed, i) for i in ranks}

    obs, act, scans, neighbors, ids, ticks = [], [], [], [], [], []
    stopped = {}
    geometry = {}
    for frame in result.ticks:
        phase = frame.tick % FRAME_STRIDE
        if phase == 0:
            traffic = {**stopped, **{step.agent_id: step.state for step in frame.agents}}
            geometry = _neighbor_frames(traffic, [step.agent_id for step in frame.agents],
                                        ranks, world)
        for step in frame.agents:
            i = step.agent_id
            if phases[i] == phase:
                obs.append(step.obs56)
                act.append(step.u_app)
                scans.append(step.scan360)
                neighbors.append(geometry[i])
                ids.append(i)
                ticks.append(frame.tick)
            if step.status == Status.COLLIDED:
                stopped[i] = step.next_state

    frame_count = len(obs)
    arrays = {
        "obs56": np.asarray(obs, dtype=np.float32).reshape(frame_count, 56),
        "act": np.asarray(act, dtype=np.float32).reshape(frame_count, 2),
        "scan360": np.rint(np.asarray(scans) * 1000).astype(np.uint16).reshape(frame_count, 360),
        "nbrs_all": np.asarray(neighbors, dtype=np.float32).reshape(frame_count, 9, 6),
        "ep_id": np.full(frame_count, seed, dtype=np.int32),
        "agent_id": np.asarray(ids, dtype=np.uint8),
        "tick": np.asarray(ticks, dtype=np.int32),
        "C": np.full(frame_count, score.C, dtype=np.float32),
    }
    outcomes = result.outcomes
    row = {
        "ep_id": seed, "seed": seed, "split": split, "N": len(specs),
        "sigma_drift": scenario.sigma_drift, "landmark_q": scenario.quadrant,
        "routes": [{"entry": spec.entry, "maneuver": spec.maneuver} for spec in specs],
        **asdict(score),
        "expert_outcome": {
            "success": [outcomes[spec.agent_id] == Status.SUCCESS for spec in specs],
            "collisions": sum(status == Status.COLLIDED for status in outcomes.values()),
            "timeouts": sum(status == Status.TIMEOUT for status in outcomes.values()),
            "deadlock": result.deadlock,
        },
        "n_frames": frame_count,
    }
    return row, arrays


@dataclass(frozen=True, slots=True)
class _Job:
    split: str
    n: int
    start: int
    episodes: int
    max_attempts: int


def _jobs(config: DatasetConfig) -> list[_Job]:
    jobs = []
    for split, seeds in seed_ranges().items():
        if split not in SPLIT_FLEETS:
            continue
        start = 0
        attempts = config.attempts_for(split)
        for n in SPLIT_FLEETS[split]:
            count = config.splits[split][n]
            for offset in range(0, count, _EPISODES_PER_JOB):
                size = min(count - offset, _EPISODES_PER_JOB)
                jobs.append(_Job(split, n, start, size, attempts))
                start += size * attempts
        if start > len(seeds):
            raise ValueError(f"{split}: jobs exceed the split's seed range")
    return jobs


def _run_job(job: _Job) -> list[tuple[int, dict, dict[str, np.ndarray]]]:
    start = job.start
    episodes = []
    for _ in range(job.episodes):
        result = run_admitted_episode(job.n, job.split, start, max_attempts=job.max_attempts)
        start += 1 + result.rejections
        row, arrays = _encode_episode(result, job.split)
        episodes.append((result.rejections, row, arrays))
    return episodes


def _parallel_episodes(jobs: list[_Job], workers: int):
    """Keep bounded results in flight and emit them in seed-block order."""
    remaining = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(_run_job, next(remaining))
                        for _ in range(min(len(jobs), 2 * workers)))
        while pending:
            future = pending.popleft()
            job = next(remaining, None)
            if job is not None:
                pending.append(pool.submit(_run_job, job))
            yield from future.result()


class _ShardWriter:
    def __init__(self, root: Path, split: str, capacity: int):
        self.path = root / split
        self.path.mkdir()
        self.capacity = capacity
        self.buffer = {name: np.empty((capacity, *shape), dtype=dtype)
                       for name, (dtype, shape) in SHARD_FIELDS.items()}
        self.used = self.shards = self.frames = 0
        self.phase_counts = np.zeros(FRAME_STRIDE, dtype=np.int64)
        self.obs_sum = np.zeros(56)
        self.obs_square_sum = np.zeros(56)
        self.is_train = split == "train"

    def append(self, arrays: dict[str, np.ndarray]):
        count = len(arrays["tick"])
        self.frames += count
        self.phase_counts += np.bincount(arrays["tick"] % FRAME_STRIDE, minlength=FRAME_STRIDE)
        start = 0
        while start < count:
            size = min(self.capacity - self.used, count - start)
            for name in self.buffer:
                self.buffer[name][self.used:self.used + size] = arrays[name][start:start + size]
            self.used += size
            start += size
            if self.used == self.capacity:
                self.flush()

    def flush(self):
        if not self.used:
            return
        arrays = {name: buffer[:self.used] for name, buffer in self.buffer.items()}
        if self.is_train:
            obs = arrays["obs56"].astype(np.float64)
            self.obs_sum += obs.sum(axis=0)
            self.obs_square_sum += np.square(obs).sum(axis=0)
        np.savez(self.path / f"shard_{self.shards:03d}.npz", **arrays)
        self.shards += 1
        self.used = 0

    def normalization(self) -> dict:
        mean = self.obs_sum / self.frames
        std = np.sqrt(np.maximum(0.0, self.obs_square_sum / self.frames - np.square(mean)))
        return {"mean": mean.tolist(), "std": std.tolist(),
                "v_max": V_MAX, "delta_max": DELTA_MAX}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _build(root: Path, config: DatasetConfig, workers: int) -> None:
    jobs = _jobs(config)
    workers = min(workers, len(jobs))
    print(f"Generating {config.dataset_id} with {workers} worker processes", flush=True)
    writers = {split: _ShardWriter(root, split, config.frames_per_shard) for split in SPLIT_FLEETS}
    rows = []
    split_episodes = Counter()
    expert: dict[int, Counter] = {}
    rejections = Counter()
    for rejected, row, arrays in _parallel_episodes(jobs, workers):
        n, split, outcome = row["N"], row["split"], row["expert_outcome"]
        rows.append(row)
        split_episodes[split] += 1
        rejections[n] += rejected
        expert.setdefault(n, Counter()).update({
            "episodes": 1, "success": all(outcome["success"]), "collisions": bool(outcome["collisions"]),
            "timeouts": bool(outcome["timeouts"]), "deadlock": outcome["deadlock"],
        })
        writers[split].append(arrays)
        if len(rows) % 50 == 0:
            print(f"{len(rows)} admitted episodes, {writers['train'].frames} train frames", flush=True)
    for writer in writers.values():
        writer.flush()

    train = writers["train"]
    if train.frames < MIN_TRAIN_FRAMES:
        raise ValueError(f"train has {train.frames} frames, requires at least {MIN_TRAIN_FRAMES}")
    with (root / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    _write_json(root / "norm.json", train.normalization())

    if talos_py.Obs56Result.obs_version != OBS_VERSION:
        raise ValueError("talos_py obs_version does not match DATA-1")
    package = THESIS.parent / "workspace/src/talos_core/package.xml"
    manifest = {
        "dataset_id": config.dataset_id,
        "config_sha256": config.config_sha256,
        "git_sha": check_output(["git", "rev-parse", "HEAD"], cwd=THESIS, text=True).strip(),
        "obs_version": OBS_VERSION,
        "talos_core_version": ET.parse(package).getroot().findtext("version"),
        "generator_version": GENERATOR_VERSION,
        "splits": {split: {"episodes": split_episodes[split], "frames": writer.frames,
                           "shards": writer.shards, "frames_by_phase": writer.phase_counts.tolist()}
                   for split, writer in writers.items()},
        "rejection_rate": {str(n): rejections[n] / (counts["episodes"] + rejections[n])
                           for n, counts in sorted(expert.items())},
        "expert": {str(n): dict(counts) for n, counts in sorted(expert.items())},
        "difficulty": difficulty_statistics(rows),
    }
    manifest["file_sha256"] = {
        name: file_sha256(root / name) for name in sorted(dataset_files(root, manifest))
    }
    _write_json(root / "manifest.json", manifest)
    verify_dataset(root, manifest, config)


def generate(config: DatasetConfig, *, force: bool = False, workers: int) -> None:
    root = config.output
    root.parent.mkdir(exist_ok=True)
    lock = os.open(root.parent, os.O_RDONLY)
    try:
        flock(lock, LOCK_EX)
        manifest_path = root / "manifest.json"
        if root.exists() and not force:
            if not manifest_path.is_file():
                raise ValueError(f"{root} has no manifest. Use --force to regenerate.")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("config_sha256") == config.config_sha256:
                verify_dataset(root, manifest, config)
                print(f"{root.relative_to(THESIS)} verified and reused")
                return

        with TemporaryDirectory(prefix=".d0-", dir=root.parent) as directory:
            staged = Path(directory) / "new"
            previous = Path(directory) / "previous"
            staged.mkdir()
            _build(staged, config, workers)
            if root.exists():
                root.rename(previous)
            try:
                staged.rename(root)
            except OSError:
                if previous.exists():
                    previous.rename(root)
                raise
        print(f"{root.relative_to(THESIS)} generated", flush=True)
    finally:
        os.close(lock)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        generate(load_config(args.config), force=args.force, workers=args.workers)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"DATA-1: {exc}\n")


if __name__ == "__main__":
    main()
