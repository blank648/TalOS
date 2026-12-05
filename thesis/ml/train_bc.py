"""Train one MODEL-1 policy using a fixed CUR-1 batch schedule."""

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor, nn

from ml.curriculum.batches import BatchPlan, build_batch_plans
from ml.models.policy import (
    OBS_TRANSFORM_VERSION,
    Normalization,
    PolicyNet,
    load_norm,
    normalize_actions,
    normalize_masked_obs_indices,
    preprocess_obs,
)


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


@contextmanager
def _deterministic_training() -> Iterator[None]:
    # Torch's RNG, thread count and determinism flags are shared by training calls.
    with _TORCH_TRAINING_LOCK:
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                yield
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            torch.set_num_threads(threads)


def _training_updates(
    plan: BatchPlan,
    norm: Normalization,
    model: PolicyNet,
    masked_obs_indices: tuple[int, ...],
    stop_update: int,
    consumed_indices: NDArray[np.int64] | None = None,
) -> Iterator[tuple[int, float]]:
    obs56, actions = _load_frames(plan)
    obs56 = preprocess_obs(obs56, norm, masked_obs_indices)
    targets = normalize_actions(actions, norm)
    batches = torch.from_numpy(plan.batches[:stop_update].copy())

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    for update, indices in enumerate(batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(obs56[indices]), targets[indices])
        loss.backward()
        optimizer.step()
        if consumed_indices is not None:
            consumed_indices[update - 1] = indices.numpy()
        yield update, loss.item()


def _fit(
    plan: BatchPlan,
    norm: Normalization,
    output_dir: Path,
    regime: str,
    seed: int,
    masked_obs_indices: tuple[int, ...] = (),
    *,
    record_audit: bool = False,
) -> dict:
    checkpoints = []
    losses = []
    checkpoint_updates = set(plan.checkpoint_updates)
    torch.manual_seed(seed)
    model = PolicyNet().float()
    audit = {}
    consumed_indices = None
    if record_audit:
        if not 0 < plan.phase1_end_update <= plan.total_updates:
            raise ValueError("the training audit requires a nonempty Phase 1")
        checkpoint_updates.add(plan.phase1_end_update)
        weights = sha256()
        for value in model.state_dict().values():
            weights.update(value.detach().numpy().astype("<f4", copy=False).tobytes())
        consumed_indices = np.empty_like(plan.batches, dtype=np.int64)
        audit = dict(
            init_seed=seed,
            batch_seed=seed,
            initial_weights_sha256=weights.hexdigest(),
            consumed_indices="consumed_indices.npy",
            third_dropped_frames=list(plan.third_dropped_frames),
            third_batch_counts=list(plan.third_batch_counts),
        )
    for update, loss in _training_updates(
        plan, norm, model, masked_obs_indices, plan.total_updates, consumed_indices,
    ):
        losses.append(loss)

        if update in checkpoint_updates:
            filename = f"checkpoint_{update:06d}.pt"
            torch.save(
                dict(
                    model_state_dict=model.state_dict(), norm=norm, regime=regime, seed=seed, update=update,
                    masked_obs_indices=masked_obs_indices, obs_transform_version=OBS_TRANSFORM_VERSION,
                ),
                output_dir / filename,
            )
            checkpoints.append(dict(update=update, path=filename))

    if consumed_indices is not None:
        np.save(output_dir / audit["consumed_indices"], consumed_indices, allow_pickle=False)
    return dict(
        regime=regime,
        seed=seed,
        U=plan.total_updates,
        phase1_end_update=plan.phase1_end_update,
        dropped_frames=plan.dropped_frames,
        omitted_batches=list(plan.omitted_batches),
        masked_obs_indices=list(masked_obs_indices),
        obs_transform_version=OBS_TRANSFORM_VERSION,
        batch_multiset_hash=plan.batch_multiset_hash,
        batch_sequence_hash=plan.batch_sequence_hash,
        checkpoints=checkpoints,
        loss=losses,
        **audit,
    )


def replay_boundary_model(
    plan: BatchPlan,
    norm: Normalization,
    seed: int,
    *,
    masked_obs_indices: Sequence[int] = (),
    reference_checkpoints: Sequence[str | Path] = (),
) -> PolicyNet:
    """Replay through the Phase 1 boundary and verify any supplied prefix checkpoints."""
    if not 0 < plan.phase1_end_update <= plan.total_updates:
        raise ValueError("a boundary replay requires a nonempty Phase 1")
    mask = normalize_masked_obs_indices(masked_obs_indices)
    references = {}
    for path in reference_checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        update = checkpoint["update"]
        if not 0 < update <= plan.phase1_end_update:
            raise ValueError(f"{path}: checkpoint update {update} is outside Phase 1")
        references.setdefault(update, []).append((path, checkpoint))

    with _deterministic_training():
        torch.manual_seed(seed)
        model = PolicyNet().float()
        for update, _ in _training_updates(plan, norm, model, mask, plan.phase1_end_update):
            for path, checkpoint in references.get(update, ()):
                expected = checkpoint["model_state_dict"]
                actual = model.state_dict()
                if (
                    checkpoint["norm"] != norm
                    or normalize_masked_obs_indices(checkpoint.get("masked_obs_indices", ())) != mask
                    or checkpoint.get("obs_transform_version", OBS_TRANSFORM_VERSION) != OBS_TRANSFORM_VERSION
                    or actual.keys() != expected.keys()
                    or any(not torch.equal(weights, expected[name]) for name, weights in actual.items())
                ):
                    raise ValueError(f"boundary replay disagrees with {path} at update {update}")
    return model


def train_bc(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    regime: str,
    seed: int,
    masked_obs_indices: Sequence[int] = (),
    max_third_batches: tuple[int, int, int] | None = None,
    record_audit: bool = False,
) -> dict:
    """Train on CPU, optionally recording consumed rows and the Phase 1 checkpoint."""
    if regime not in REGIMES:
        raise ValueError(f"unknown CUR-1 regime: {regime!r}")
    mask = normalize_masked_obs_indices(masked_obs_indices)
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"run directory already contains files: {output_dir}")

    norm = load_norm(dataset_dir / "norm.json")
    plan_options = {} if max_third_batches is None else {"max_third_batches": max_third_batches}
    plan = build_batch_plans(dataset_dir, batch_seed=seed, **plan_options)[regime]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".train_bc-", dir=output_dir.parent) as staging:
        run_dir = Path(staging) / "run"
        run_dir.mkdir()
        with _deterministic_training():
            summary = _fit(plan, norm, run_dir, regime, seed, mask, record_audit=record_audit)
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
    parser.add_argument("--masked-obs-indices", type=int, nargs="*", default=())
    parser.add_argument("--max-third-batches", type=int, nargs=3, metavar=("EASY", "MEDIUM", "HARD"))
    args = parser.parse_args()
    train_bc(
        args.dataset_dir, args.output_dir, regime=args.regime, seed=args.seed,
        masked_obs_indices=args.masked_obs_indices,
        max_third_batches=tuple(args.max_third_batches) if args.max_third_batches is not None else None,
    )


if __name__ == "__main__":
    main()
