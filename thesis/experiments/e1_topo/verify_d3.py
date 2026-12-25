"""Replay every D3 candidate and compare its outcomes and retained rows read-only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
import json
import os

import numpy as np

from ml.dataset.generate_d3 import _attempt
from ml.dataset.schema import SHARD_FIELDS, THESIS
from tools.dod import audit_ccr08_dataset


def _shard_arrays(root, shards):
    for name in shards:
        with np.load(root / name, allow_pickle=False) as arrays:
            yield {field: arrays[field] for field in SHARD_FIELDS}


def replay(workers):
    if workers < 1:
        raise ValueError("D3 replay requires at least one worker")
    root = THESIS / "data" / "d3"
    _, inventory, shards = audit_ccr08_dataset()
    stored = _shard_arrays(root, shards)
    current = next(stored)
    offset = 0
    count = 0
    with (
        (root / "attempts.jsonl").open(encoding="utf-8") as attempt_log,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for lines in batched(attempt_log, 2 * workers):
            attempts = [json.loads(line) for line in lines]
            jobs = [(attempt["topology"], attempt["N"], attempt["seed"]) for attempt in attempts]
            for line, (attempt, episode, arrays) in zip(lines, pool.map(_attempt, jobs), strict=True):
                count += 1
                seed = attempt["seed"]
                if json.dumps(attempt, allow_nan=False) + "\n" != line:
                    raise ValueError(f"G6 replay differs from the outcome log at seed {seed}")
                if episode is None:
                    continue
                if episode != inventory[seed]:
                    raise ValueError(f"G6 replay differs from the episode inventory at seed {seed}")
                start, frames = 0, episode["n_frames"]
                while start < frames:
                    if offset == len(current["tick"]):
                        current = next(stored)
                        offset = 0
                    size = min(frames - start, len(current["tick"]) - offset)
                    for name in SHARD_FIELDS:
                        np.testing.assert_array_equal(
                            arrays[name][start:start + size], current[name][offset:offset + size],
                            err_msg=f"G6 replay differs at seed {seed}, field {name}",
                        )
                    offset += size
                    start += size
            if count // 250 != (count - len(lines)) // 250:
                print(f"D3 replay verified {count} candidates", flush=True)
    if offset != len(current["tick"]) or next(stored, None) is not None:
        raise ValueError("G6 replay left unread rows")
    print(f"D3 replay verified {count} candidates and all {len(inventory)} accepted episodes.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    replay(parser.parse_args().workers)
