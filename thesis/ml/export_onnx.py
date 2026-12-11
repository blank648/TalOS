"""Export and verify a D2 PolicyNet checkpoint with raw observations and physical actions."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch

from ml.models.policy import OBS_TRANSFORM_VERSION, RawObsPolicy


PARITY_TOL = 1e-5


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _verify(
    policy: RawObsPolicy, model: Path, observations: Path | None,
) -> tuple[float, np.ndarray, np.ndarray]:
    mean = np.asarray(policy.norm["mean"], dtype=np.float32)
    std = np.asarray(policy.norm["std"], dtype=np.float32)
    scale = np.where(std == 0, np.float32(1), std)
    if observations is None:
        rng = np.random.default_rng(0)
        obs = mean + scale * rng.standard_normal((32, 56), dtype=np.float32)
    else:
        obs = np.load(observations, allow_pickle=False)
        if obs.dtype != np.float32 or obs.ndim != 2 or obs.shape[1] != 56 or not len(obs):
            raise ValueError("--observations must contain a nonempty float32 array of shape (N, 56)")
    if not np.isfinite(obs).all():
        raise ValueError("observations must be finite")

    masked_probe = obs.copy()
    masked_probe[:, 3] += scale[3]
    active_probe = obs.copy()
    active_probe[:, 0] += scale[0]
    probes = np.concatenate((obs, masked_probe, active_probe))

    with torch.inference_mode():
        expected = policy(torch.from_numpy(probes)).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    actual, = session.run(["actions"], {"obs56": probes})

    max_abs_err = float(np.max(np.abs(actual - expected)))
    if not max_abs_err <= PARITY_TOL:
        raise ValueError(f"PyTorch/ONNX parity failed: max_abs_err={max_abs_err:.9g} > {PARITY_TOL}")
    for backend, actions in (("PyTorch", expected), ("ONNX", actual)):
        base, masked, active = np.split(actions, 3)
        if not np.array_equal(base, masked):
            raise ValueError(f"{backend} actions changed when perturbing masked obs56[3]")
        if not np.max(np.abs(base - active)) > PARITY_TOL:
            raise ValueError(f"{backend} actions are insensitive to obs56[0]")

    return max_abs_err, obs, expected[:len(obs)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="D2 PolicyNet checkpoint (.pt)")
    parser.add_argument("output", type=Path, help="output model (.onnx)")
    parser.add_argument("--observations", type=Path, help="raw float32 (N, 56) .npy verification inputs")
    parser.add_argument("--reference-cases", type=Path, help="write inputs and PyTorch actions as JSON")
    args = parser.parse_args()
    if args.output.suffix != ".onnx":
        parser.error("output must have the .onnx extension")
    if args.observations is not None and args.observations.suffix != ".npy":
        parser.error("--observations must have the .npy extension")
    metadata_path = args.output.with_suffix(".json")
    paths = [args.checkpoint, args.output, metadata_path]
    paths.extend(path for path in (args.observations, args.reference_cases) if path is not None)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("input and output paths must be distinct")

    checkpoint_sha256 = _sha256(args.checkpoint)
    policy = RawObsPolicy.from_checkpoint(args.checkpoint)
    if policy.masked_obs_indices != (3,):
        parser.error("D2 export requires masked_obs_indices=[3]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        model = Path(temp) / args.output.name
        policy.export_onnx(model)
        max_abs_err, obs, expected = _verify(policy, model, args.observations)
        metadata = {
            "checkpoint": args.checkpoint.as_posix(),
            "checkpoint_sha256": checkpoint_sha256,
            "onnx_sha256": _sha256(model),
            "obs_transform_version": OBS_TRANSFORM_VERSION,
            "masked_obs_indices": list(policy.masked_obs_indices),
            "norm": policy.norm,
            "actions_physical": True,
            "max_abs_err": max_abs_err,
        }
        staged_metadata = model.with_suffix(".json")
        _write_json(staged_metadata, metadata)
        model.replace(args.output)
        staged_metadata.replace(metadata_path)

    if args.reference_cases is not None:
        _write_json(args.reference_cases, {
            "onnx_sha256": metadata["onnx_sha256"],
            "cases": [{"obs56": x.tolist(), "expected_actions": y.tolist()} for x, y in zip(obs, expected)],
        })
    print(f"Exported {args.output} (max_abs_err={max_abs_err:.9g})")


if __name__ == "__main__":
    main()
