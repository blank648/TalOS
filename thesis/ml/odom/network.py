"""Deterministic residual learning under the ODOM-1 interval operator."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .operator import FEATURES
from .plant import SCAN_NS, TICK_NS


PARAMETERS = 5_410
BATCH_SIZE = 64
UPDATES = 4_000
SEEDS = tuple(range(5))
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
TICKS_PER_INTERVAL = SCAN_NS // TICK_NS


class ResidualOdomNet(nn.Module):
    """Map raw time-major windows to longitudinal and lateral residuals in m/s."""

    def __init__(self, mean, scale):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32, device="cpu").clone()
        scale = torch.as_tensor(scale, dtype=torch.float32, device="cpu").clone()
        if (mean.shape != (FEATURES,) or scale.shape != mean.shape
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                or torch.any(scale < 1e-6)):
            raise ValueError("Invalid calibration standardization")
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.layers = nn.Sequential(
            nn.Linear(FEATURES, 64, device="cpu", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(64, 32, device="cpu", dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(32, 2, device="cpu", dtype=torch.float32),
        )

    def forward(self, odom_window):
        return self.layers((odom_window - self.mean) / self.scale)

    @torch.inference_mode()
    def residual(self, windows):
        return self(torch.as_tensor(windows, dtype=torch.float32, device="cpu")).numpy()


@dataclass(frozen=True)
class IntervalBatch:
    windows: torch.Tensor
    projection: torch.Tensor
    nominal_error: torch.Tensor

    def select(self, indices):
        return IntervalBatch(self.windows[indices], self.projection[indices], self.nominal_error[indices])


def assemble_intervals(trajectories):
    """Stack complete accepted intervals in ascending trajectory and scan order."""
    windows, projection, nominal_error = [], [], []
    for row in trajectories:
        operator = row.operator
        count = len(operator.duration_s)
        if (len(operator.ticks) != count * TICKS_PER_INTERVAL
                or not np.array_equal(operator.first, np.arange(count) * TICKS_PER_INTERVAL)):
            raise ValueError("Training requires complete aligned five-tick intervals")
        windows.append(row.ticks.windows[operator.ticks].reshape(count, TICKS_PER_INTERVAL, FEATURES))
        fraction = operator.weights_s.reshape(count, TICKS_PER_INTERVAL) / operator.duration_s[:, None]
        rotations = operator.rotations.reshape(count, TICKS_PER_INTERVAL, 2, 2)
        projection.append(rotations * fraction[..., None, None])
        nominal_error.append(operator.error(row.ticks.nominal, row.target))
    return IntervalBatch(*(torch.from_numpy(np.concatenate(parts).astype(np.float32))
                           for parts in (windows, projection, nominal_error)))


def interval_loss(model, batch):
    residual = model(batch.windows.reshape(-1, FEATURES)).reshape(*batch.windows.shape[:2], 2)
    projected = torch.einsum("ntab,ntb->na", batch.projection, residual)
    return (projected + batch.nominal_error).square().sum(dim=1).mean()


def batch_schedule(intervals, seed):
    """Pack consecutive PCG64 permutations into full batches, across cycle boundaries."""
    if intervals < BATCH_SIZE:
        raise ValueError("Insufficient accepted intervals for one batch")
    total = UPDATES * BATCH_SIZE
    rng = np.random.Generator(np.random.PCG64(seed))
    cycles = (rng.permutation(intervals).astype("<i4") for _ in range((total + intervals - 1) // intervals))
    return np.concatenate(list(cycles))[:total].reshape(UPDATES, BATCH_SIZE)


def deterministic_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def train(batch, mean, scale, seed):
    deterministic_cpu()
    schedule = batch_schedule(len(batch.windows), seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ResidualOdomNet(mean, scale)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, foreach=False, fused=False,
    )
    for indices in torch.from_numpy(schedule.astype(np.int64)):
        optimizer.zero_grad(set_to_none=True)
        loss = interval_loss(model, batch.select(indices))
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss) or any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite training result")
    return model.eval(), schedule, float(loss.detach())
