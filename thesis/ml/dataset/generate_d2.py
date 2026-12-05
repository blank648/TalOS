"""Collect the preregistered D2/train on perturbed expert trajectories."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from fcntl import LOCK_EX, flock
from itertools import batched, islice
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from sim2d.dart import DartExpert, SIGMA_DELTA_RAD, WINDOW_TICKS
from sim2d.params import load_vehicle_params
from sim2d.scenario import seed_for_split, seed_ranges
from sim2d.sim import AdmissionExhausted, Status, run_admitted_episode, run_episode
from tools.dod import check_ccr05_prereg

from .difficulty import score_difficulty
from .generate import _encode_episode, _ShardWriter, _write_json
from .schema import SHARD_FIELDS, THESIS, file_sha256


CONFIG = THESIS / "configs/dataset_d2.yaml"
SOURCE_HASHES = {
    "d0": "f1c462c149ddffb293aab41488a21f37c59a961b831ca44f34d167f39a3d89f1",
    "d1": "95299f4af831575c63b1edb9a08403a678efd43bce9dfc013d017f1cf150dc16",
}


class TrainExhausted(RuntimeError):
    """The train range ended before the current group reached its quota."""


def select_frames(arrays, scenario, labels, nominal_c, dt):
    delays = {a.agent_id: a.start_delay for a in scenario.agents}
    keep = arrays["tick"] * dt >= [delays[i] for i in arrays["agent_id"]]
    selected = {name: arrays[name][keep] for name in SHARD_FIELDS}
    keys = zip(selected["tick"], selected["agent_id"], strict=True)
    selected["act"][:] = [labels[key] for key in keys]
    selected["C"].fill(np.float32(nominal_c))
    return selected


def _outcome(result):
    return {
        "admitted": result.admitted,
        "collisions": sum(status == Status.COLLIDED for status in result.outcomes.values()),
        "outcomes": {i: status.value for i, status in result.outcomes.items()},
        "admission_failure": asdict(result.admission_failure) if result.admission_failure else None,
    }


def _attempt(job):
    n, index, original = job
    seed = seed_for_split("train", index)
    attempt = dict(N=n, ep_id=seed, split_index=index, origin="d0" if original else "replacement",
                   nominal={"admitted": False}, collection=None, accepted=False, reason=None)
    try:
        nominal = run_admitted_episode(n, "train", index, max_attempts=1)
    except AdmissionExhausted:
        if original is not None:
            raise ValueError(f"D0 admission failed on replay for {seed}")
        attempt["reason"] = "nominal_inadmissible"
        return attempt, None

    scenario = nominal.scenario
    score = asdict(score_difficulty(scenario))
    if scenario.episode_seed != seed or (original is not None and
            any(original[key] != value for key, value in score.items())):
        raise ValueError(f"Nominal replay differs from D0 or requested seed {seed}")
    attempt["nominal"] = {**_outcome(nominal), **score}
    del nominal
    expert = DartExpert(scenario)
    perturbed = run_episode(scenario, policy_fn=expert)
    collection = attempt["collection"] = _outcome(perturbed)
    if not collection["admitted"] or collection["collisions"]:
        attempt["reason"] = "+".join(reason for reason, active in (
            ("dart_inadmissible", not collection["admitted"]),
            ("dart_collision", collection["collisions"]),
        ) if active)
        return attempt, None

    # DATA-1 supplies scan-time neighbor geometry, held scans and the D1 sampling phase.
    _, arrays = _encode_episode(perturbed, "train")
    selected = select_frames(arrays, scenario, expert.labels, score["C"], load_vehicle_params().dt)
    if not len(selected["tick"]):
        raise ValueError(f"Accepted episode {seed} has no retained frames")
    attempt["accepted"] = True
    return attempt, selected


def collect(rows, quotas, train_range, workers, run_batch):
    """Issue only required candidates and consume ordered results independently of workers."""
    reserved = {row["ep_id"] for row in rows}
    if len(reserved) != len(rows) or any(seed not in train_range for seed in reserved):
        raise ValueError("Invalid D0/train IDs")
    replacements = (i for i in range(len(train_range)) if seed_for_split("train", i) not in reserved)
    for n, quota in sorted(quotas.items()):
        accepted = 0
        originals = ((n, train_range.index(row["ep_id"]), row) for row in rows if row["N"] == n)
        for group in batched(originals, workers):
            for attempt, arrays in run_batch(group):
                accepted += attempt["accepted"]
                yield attempt, arrays
        while accepted < quota:
            group = [(n, i, None) for i in islice(replacements, min(workers, quota - accepted))]
            if not group:
                raise TrainExhausted(f"train exhausted at N={n}: accepted {accepted}/{quota}")
            for attempt, arrays in run_batch(group):
                accepted += attempt["accepted"]
                yield attempt, arrays
        print(f"N={n}: {accepted}/{quota} accepted", flush=True)


def _source_hashes(data):
    hashes = {name: file_sha256(data / name / "manifest.json") for name in SOURCE_HASHES}
    if hashes != SOURCE_HASHES:
        raise ValueError("D0/D1 manifest differs from the frozen baseline")
    return hashes


def _build(stage, data, config, rows, provenance, workers):
    quotas = config["splits"]["train"]
    writer = _ShardWriter(stage, "train", config["frames_per_shard"])
    with (stage / "attempts.jsonl").open("x", encoding="utf-8") as attempts, (
        stage / "episodes.jsonl"
    ).open("x", encoding="utf-8") as episodes, ProcessPoolExecutor(max_workers=workers) as pool:
        results = collect(rows, quotas, seed_ranges()["train"], workers,
                          lambda group: pool.map(_attempt, group))
        for attempt, arrays in results:
            attempts.write(json.dumps(attempt, allow_nan=False) + "\n")
            if arrays is not None:
                writer.append(arrays)
                row = dict(split="train", seed=attempt["ep_id"], n_frames=len(arrays["tick"]),
                           C=attempt["nominal"]["C"])
                row.update({key: attempt[key] for key in ("N", "ep_id", "nominal", "collection")})
                episodes.write(json.dumps(row, allow_nan=False) + "\n")
    writer.flush()
    _write_json(stage / "norm.json", writer.normalization())
    files = sorted(path for path in stage.rglob("*") if path.is_file())
    _write_json(stage / "manifest.json", {
        "dataset_id": "d2", "provenance": provenance, "config_sha256": file_sha256(CONFIG),
        "splits": {"train": {"episodes": sum(quotas.values()), "frames": writer.frames,
                             "shards": writer.shards, "frames_by_phase": writer.phase_counts.tolist()}},
        "sigma_delta_rad": SIGMA_DELTA_RAD, "window_ticks": WINDOW_TICKS,
        "source_manifest_sha256": _source_hashes(data),
        "file_sha256": {str(path.relative_to(stage)): file_sha256(path) for path in files},
    })


def generate(workers):
    data = THESIS / "data"
    root = data / "d2"
    lock = os.open(data, os.O_RDONLY)
    try:
        flock(lock, LOCK_EX)
        provenance, _ = check_ccr05_prereg(require_empty=True)
        _source_hashes(data)
        config = yaml.safe_load(CONFIG.read_bytes())
        if (workers < 1 or config["dataset_id"] != "d2" or
                (config["sigma_delta_rad"], config["window_ticks"]) != (SIGMA_DELTA_RAD, WINDOW_TICKS)):
            raise ValueError("Invalid D2 configuration")
        source = data / "d0"
        manifest = json.loads((source / "manifest.json").read_bytes())
        if file_sha256(source / "episodes.jsonl") != manifest["file_sha256"]["episodes.jsonl"]:
            raise ValueError("D0 inventory checksum mismatch")
        with (source / "episodes.jsonl").open(encoding="utf-8") as stream:
            rows = [r for r in map(json.loads, stream) if r["split"] == "train"]
        if Counter(r["N"] for r in rows) != config["splits"]["train"]:
            raise ValueError("D2 quotas differ from frozen D0/train")
        root.mkdir()
        # Stage inside the allowed tree. The atomic manifest rename commits the dataset.
        try:
            with TemporaryDirectory(prefix=".staging-", dir=root) as temp:
                stage = Path(temp)
                try:
                    _build(stage, data, config, rows, provenance, workers)
                except TrainExhausted:
                    (stage / "attempts.jsonl").rename(root / "attempts.jsonl")
                    raise
                for name in ("train", "episodes.jsonl", "attempts.jsonl", "norm.json", "manifest.json"):
                    (stage / name).rename(root / name)
        finally:
            if not any(root.iterdir()):
                root.rmdir()
    finally:
        os.close(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    generate(parser.parse_args().workers)
