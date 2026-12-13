"""Publish the official CCR06-02 norm (python -B -m experiments.e3_distillation.write_e3_norm)."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from ml.dataset.schema import file_sha256
from ml.models.e3_inputs import SATURATION_MM, valid_neighbor_slots
from tools.dod import THESIS, check_ccr06_prereg


def _population(count: int, total, squares) -> dict:
    if not count:
        raise ValueError("D2/train has no valid values for privileged normalization")
    mean = total / count
    std = np.sqrt(np.maximum(0.0, squares / count - mean**2))
    return {"count": count, "mean": mean.tolist(), "std": std.tolist()}


def _statistics(paths: list[Path]) -> dict:
    scan_count = neighbor_count = 0
    scan_sum = scan_squares = np.float64(0)
    neighbor_sum = np.zeros(4, dtype=np.float64)
    neighbor_squares = np.zeros_like(neighbor_sum)
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            scan_mm = shard["scan360"]
            scan = scan_mm[scan_mm < SATURATION_MM].astype(np.float64) / 1000
            neighbors = shard["nbrs_all"]
            features = neighbors[valid_neighbor_slots(neighbors), :4].astype(np.float64)
            scan_count += scan.size
            scan_sum += scan.sum()
            scan_squares += np.square(scan).sum()
            neighbor_count += len(features)
            neighbor_sum += features.sum(axis=0)
            neighbor_squares += np.square(features).sum(axis=0)
    return {
        "scan360": _population(scan_count, scan_sum, scan_squares),
        "nbrs_all": _population(neighbor_count, neighbor_sum, neighbor_squares),
    }


def write_privileged_norm() -> Path:
    """Verify frozen inputs and destinations before publishing the D2/train statistics."""
    provenance, _ = check_ccr06_prereg(require_empty=True)
    dataset = THESIS / "data/d2"
    manifest = (dataset / "manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != provenance["manifest_sha256"]:
        raise ValueError("D2 manifest SHA-256 mismatch")
    hashes = json.loads(manifest)["file_sha256"]
    paths = sorted((dataset / "train").glob("shard_*.npz"))
    if {path.relative_to(dataset).as_posix() for path in paths} != {
        name for name in hashes if Path(name).match("train/shard_*.npz")
    }:
        raise ValueError("D2/train shard inventory differs from the frozen manifest")
    for name, digest in hashes.items():
        if file_sha256(dataset / name) != digest:
            raise ValueError(f"D2 frozen input SHA-256 mismatch: {name}")
    payload = json.dumps({"provenance": provenance, **_statistics(paths)},
                         indent=2, sort_keys=True, allow_nan=False) + "\n"

    current, _ = check_ccr06_prereg(require_empty=True)
    if current != provenance:
        raise ValueError("CCR-06 execution provenance changed while computing statistics")
    output = THESIS / "runs/e3/norm_privileged.json"
    output.parent.mkdir(parents=True, exist_ok=False)
    created = False
    try:
        with output.open("x", encoding="utf-8") as stream:
            created = True
            stream.write(payload)
    except OSError:
        if created:
            output.unlink()
        output.parent.rmdir()
        raise
    return output


if __name__ == "__main__":
    path = write_privileged_norm()
    print(f"{path.relative_to(THESIS)} SHA-256: {file_sha256(path)}")
