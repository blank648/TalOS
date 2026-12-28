"""Freeze C++ parity inputs and expected values from the audited Python pipeline."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

FIXTURES = Path(__file__).with_name("fixtures")
THESIS = Path(__file__).resolve().parents[4] / "thesis"
sys.path.insert(0, str(THESIS))

from ml.odom.dataset import _stream
from ml.odom.network import ResidualOdomNet, deterministic_cpu
from ml.odom.operator import align, predict, rotate
from ml.odom.ridge import Normalization, residual_velocity


SOURCES = {
    "ridge_k20.json": "baselines/ridge_k20.json",
    "norm_k20.json": "baselines/norm_k20.json",
    "mlp_k20_s0.onnx": "onnx/mlp_k20_s0.onnx",
    "mlp_k20_s0.json": "onnx/mlp_k20_s0.json",
    "real_windows.npy": "onnx/real_windows.npy",
    "mlp_k20_s0_edges.npy": "onnx/mlp_k20_s0_edges.npy",
    "validation_21000000.npz": "observed/validation/21000000.npz",
    "validation_21000001.npz": "observed/validation/21000001.npz",
}
REFERENCE = "python_reference.json"
TICKS = 1000


def read_json(path):
    return json.loads(path.read_bytes())


def trajectory(path, ridge, mlp):
    with np.load(path, allow_pickle=False) as data:
        ticks = align(data["tick_time_ns"], *(_stream(data, name) for name in ("command", "imu", "lia")))
        valid = ticks.window_valid
        velocities = {name: predict(ticks, residual) for name, residual in
                      (("nominal", None), ("ridge", ridge), ("mlp", mlp))}
        take = slice(1, TICKS + 1)
        return {
            "source": path.name,
            "initial_gyro": data["imu"][0].tolist(),
            "imu": data["imu"][1:2 * TICKS + 1].tolist(),
            "lia": data["lia"][1:2 * TICKS + 1].tolist(),
            "cmd": data["command"][:TICKS].tolist(),
            "sample": ticks.samples[take].tolist(),
            "window_valid": valid[take].tolist(),
            "yaw": ticks.yaw[take].tolist(),
            "twist": {name: np.column_stack((velocity[take], ticks.samples[take, -1])).tolist()
                      for name, velocity in velocities.items()},
            "position": {name: np.cumsum(rotate(ticks.yaw[take], velocity[take]) * 0.020, axis=0).tolist()
                         for name, velocity in velocities.items()},
        }


def reference_bytes(root):
    deterministic_cpu()
    norm = read_json(root / SOURCES["norm_k20.json"])
    beta = np.asarray(read_json(root / SOURCES["ridge_k20.json"])["beta"])
    normalization = Normalization(np.asarray(norm["mean"]), np.asarray(norm["population_std"]),
                                  norm["unique_windows"])
    model = ResidualOdomNet(norm["mean"], norm["scale"]).eval()
    checkpoint = root / "training/mlp_k20_s0.npz"
    with np.load(checkpoint, allow_pickle=False) as saved:
        model.load_state_dict({key: torch.from_numpy(saved[key]) for key in saved.files})

    def ridge(windows):
        return residual_velocity(beta, normalization, windows)

    def mlp(windows):
        return model.residual(windows)

    reference = {
        "schema": "ccr09-04-reference/1",
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "source_sha256": {name: sha256((root / path).read_bytes()).hexdigest() for name, path in SOURCES.items()},
        "residuals": {},
        "trajectories": [trajectory(root / path, ridge, mlp) for name, path in SOURCES.items() if name.endswith(".npz")],
    }
    for name in ("real_windows.npy", "mlp_k20_s0_edges.npy"):
        windows = np.load(root / SOURCES[name], allow_pickle=False)
        reference["residuals"][name] = {"ridge": ridge(windows).tolist(), "mlp": mlp(windows).tolist()}
    return (json.dumps(reference, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", action="store_true")
    args = parser.parse_args()
    root = THESIS / "runs/e4_odom_sim"
    data = reference_bytes(root)
    if args.vendor:
        for name, path in SOURCES.items():
            (FIXTURES / name).write_bytes((root / path).read_bytes())
        (FIXTURES / REFERENCE).write_bytes(data)
    else:
        assert (FIXTURES / REFERENCE).read_bytes() == data


if __name__ == "__main__":
    main()
