"""Frozen E3 observation transforms for D2 shards and SIM-1 inference."""

import json
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


E3_MASK = (3,)
SATURATION_MM = 6000
FRONT_SHIFT = 5


class PopulationStats[T](TypedDict):
    count: int
    mean: T
    std: T


class PrivilegedNorm(TypedDict):
    provenance: dict[str, str]
    scan360: PopulationStats[float]
    nbrs_all: PopulationStats[list[float]]


def load_privileged_norm(path: str | Path, expected_sha256: str) -> PrivilegedNorm:
    """Verify the bytes used for normalization against the recorded digest."""
    payload = Path(path).read_bytes()
    digest = sha256(payload).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{path}: SHA-256 mismatch (expected {expected_sha256}, got {digest})")
    return json.loads(payload)


def transform_scan360(
    scan_mm: NDArray[np.uint16], stats: PopulationStats[float],
) -> NDArray[np.float32]:
    """Return (..., 2, 360) in Conv1d layout, with the front sector first."""
    meters = scan_mm.astype(np.float32) / np.float32(1000)
    saturated = scan_mm == SATURATION_MM
    dist = (meters - np.float32(stats["mean"])) / np.float32(stats["std"] or 1.0)
    channels = np.stack((np.where(saturated, np.float32(0), dist), saturated), axis=-2)
    return np.roll(channels, FRONT_SHIFT, axis=-1)


def valid_neighbor_slots(nbrs_all: NDArray[np.float32]) -> NDArray[np.bool_]:
    ranks = nbrs_all[..., 4]
    return (ranks >= 1) & (ranks <= 4)


def transform_neighbors(
    nbrs_all: NDArray[np.float32], stats: PopulationStats[list[float]],
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Return (..., slots, 9) features and a True-for-padding attention mask."""
    padding_mask = ~valid_neighbor_slots(nbrs_all)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    geometry = (nbrs_all[..., :4] - mean) / np.where(std == 0, np.float32(1), std)
    ranks = nbrs_all[..., 4:5] == np.arange(1, 5)
    relevant = nbrs_all[..., 5:6] != 0
    features = np.concatenate((geometry, ranks, relevant), axis=-1, dtype=np.float32)
    features[padding_mask] = 0
    return features, padding_mask
