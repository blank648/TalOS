"""Evaluate the nominal expert on the fixed G-EXP cohorts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from subprocess import check_output
import sys
from tempfile import TemporaryDirectory

THESIS = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(THESIS))

from sim2d.scenario import seed_for_split
from sim2d.sim import Status, run_admitted_episode


FLEET_SIZES = (1, 2, 3, 5, 10)
EPISODES = 200
BLOCK_EPISODES = 25
MAX_ATTEMPTS = 128
OUTCOME_METRICS = ("success", "collisions", "timeout", "deadlock")


def evaluate_block(n: int, split: str, start_index: int) -> dict:
    index = start_index
    counts = dict.fromkeys(OUTCOME_METRICS, 0)
    for _ in range(BLOCK_EPISODES):
        result = run_admitted_episode(n, split, index, max_attempts=MAX_ATTEMPTS)
        index += result.rejections + 1
        outcomes = result.outcomes.values()
        counts["success"] += result.success
        counts["collisions"] += Status.COLLIDED in outcomes
        counts["timeout"] += Status.TIMEOUT in outcomes
        counts["deadlock"] += result.deadlock
    return {
        "first_seed": seed_for_split(split, start_index),
        "last_seed": result.scenario.episode_seed,
        "attempts": index - start_index,
        "counts": counts,
    }


def summarize(split: str, blocks: list[dict]) -> dict:
    blocks.sort(key=lambda block: block["first_seed"])
    episodes = len(blocks) * BLOCK_EPISODES
    attempts = sum(block["attempts"] for block in blocks)
    total_rejections = attempts - episodes
    return {
        "episodes": episodes,
        **{
            metric: sum(block["counts"][metric] for block in blocks) / episodes
            for metric in OUTCOME_METRICS
        },
        "rejection_rate": total_rejections / attempts,
        "total_rejections": total_rejections,
        "attempts": attempts,
        "split": split,
        "first_seed": blocks[0]["first_seed"],
        "last_seed": blocks[-1]["last_seed"],
        "seed_blocks": blocks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    git_sha = check_output(["git", "rev-parse", "HEAD"], cwd=THESIS, text=True).strip()
    splits = {n: "heldout_n10" if n == 10 else "test" for n in FLEET_SIZES}
    blocks = {n: [] for n in FLEET_SIZES}
    blocks_per_fleet = EPISODES // BLOCK_EPISODES
    jobs = len(FLEET_SIZES) * blocks_per_fleet

    with ProcessPoolExecutor(max_workers=min(args.workers, jobs)) as pool:
        pending = {}
        # Give the largest fleets a head start, with fixed ranges independent of workers.
        for fleet_index, n in reversed(list(enumerate(FLEET_SIZES))):
            fleet_start = 0 if n == 10 else fleet_index * EPISODES * MAX_ATTEMPTS
            for block_index in range(blocks_per_fleet):
                start_index = fleet_start + block_index * BLOCK_EPISODES * MAX_ATTEMPTS
                pending[pool.submit(evaluate_block, n, splits[n], start_index)] = n
        for future in as_completed(pending):
            n = pending[future]
            block = future.result()
            blocks[n].append(block)
            print(f"N={n}: {len(blocks[n]) * BLOCK_EPISODES}/{EPISODES} admitted", flush=True)

    summary = {
        "git_sha": git_sha,
        "by_n": {str(n): summarize(splits[n], blocks[n]) for n in FLEET_SIZES},
    }
    output = THESIS / "results/e0_expert/summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp_dir:
        pending_output = Path(tmp_dir) / output.name
        pending_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        pending_output.replace(output)
    print(output.relative_to(THESIS))


if __name__ == "__main__":
    main()
