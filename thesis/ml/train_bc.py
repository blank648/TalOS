"""Train one MODEL-1 policy using a fixed CUR-1 batch schedule."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import torch
from torch import Tensor, nn

from ml.curriculum.batches import BatchPlan, build_batch_plans
from ml.models.policy import Normalization, PolicyNet, load_norm, normalize_actions, normalize_obs


REGIMES = ("Uniform", "Curriculum", "Anti")
_TORCH_TRAINING_LOCK = Lock()


def _load_frames(plan: BatchPlan) -> tuple[Tensor, Tensor]:
    frames = plan.shard_offsets[-1]
    obs56 = np.empty((frames, 56), dtype=np.float32)
    actions = np.empty((frames, 2), dtype=np.float32)
    for path, start, stop in zip(plan.train_shards, plan.shard_offsets, plan.shard_offsets[1:]):
        with np.load(path, allow_pickle=False) as shard:
            obs, act = shard["obs56"], shard["act"]
        if obs.shape != (stop - start, 56) or act.shape != (stop - start, 2):
            raise ValueError(f"{path}: obs56 or act shape disagrees with the batch plan")
        obs56[start:stop], actions[start:stop] = obs, act
    return torch.from_numpy(obs56), torch.from_numpy(actions)


def _fit(plan: BatchPlan, norm: Normalization, output_dir: Path, regime: str, seed: int) -> dict:
    obs56, actions = _load_frames(plan)
    obs56 = normalize_obs(obs56, norm)
    targets = normalize_actions(actions, norm)
    batches = torch.from_numpy(plan.batches.copy())

    torch.manual_seed(seed)
    model = PolicyNet().float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    checkpoints = []
    losses = []
    checkpoint_updates = set(plan.checkpoint_updates)
    for update, indices in enumerate(batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(obs56[indices]), targets[indices])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if update in checkpoint_updates:
            filename = f"checkpoint_{update:06d}.pt"
            torch.save(
                dict(model_state_dict=model.state_dict(), norm=norm, regime=regime, seed=seed, update=update),
                output_dir / filename,
            )
            checkpoints.append(dict(update=update, path=filename))

    return dict(
        regime=regime,
        seed=seed,
        U=plan.total_updates,
        phase1_end_update=plan.phase1_end_update,
        dropped_frames=plan.dropped_frames,
        batch_multiset_hash=plan.batch_multiset_hash,
        batch_sequence_hash=plan.batch_sequence_hash,
        checkpoints=checkpoints,
        loss=losses,
    )


def train_bc(dataset_dir: str | Path, output_dir: str | Path, *, regime: str, seed: int) -> dict:
    """Train on CPU and write checkpoints and summary.json to a new or empty run directory."""
    if regime not in REGIMES:
        raise ValueError(f"unknown CUR-1 regime: {regime!r}")
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"run directory already contains files: {output_dir}")

    norm = load_norm(dataset_dir / "norm.json")
    plan = build_batch_plans(dataset_dir, batch_seed=seed)[regime]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Torch's RNG, thread count and determinism flags are shared by training calls.
    with _TORCH_TRAINING_LOCK, TemporaryDirectory(prefix=".train_bc-", dir=output_dir.parent) as staging:
        run_dir = Path(staging) / "run"
        run_dir.mkdir()
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                summary = _fit(plan, norm, run_dir, regime, seed)
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            torch.set_num_threads(threads)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        run_dir.replace(output_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    train_bc(args.dataset_dir, args.output_dir, regime=args.regime, seed=args.seed)


if __name__ == "__main__":
    main()
