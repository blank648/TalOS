"""Export and audit the ten final CCR06-03 raw-observation Student policies."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ml.dataset.schema import file_sha256
from ml.export_onnx import PARITY_TOL
from ml.models.e3_inputs import E3_MASK
from ml.models.policy import RawObsPolicy
from ml.train_e3 import TEACHERS


def audit_onnx(policy: RawObsPolicy, path: Path, observations: np.ndarray) -> dict[str, float]:
    """Check graph structure and compare physical actions at two batch sizes."""
    graph = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(graph)
    if {op.version for op in graph.opset_import if op.domain in ("", "ai.onnx")} != {17}:
        raise ValueError(f"{path}: expected ONNX opset 17")
    if [node.name for node in graph.graph.input] != ["obs56"] or [
        node.name for node in graph.graph.output
    ] != ["actions"]:
        raise ValueError(f"{path}: expected obs56 input and actions output")
    tensor_type = graph.graph.input[0].type.tensor_type
    dims = tensor_type.shape.dim
    if len(dims) != 2 or not dims[0].dim_param or dims[1].dim_value != 56 or tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError(f"{path}: expected a dynamic batch of 56 float32 observations")
    if (observations.dtype != np.float32 or observations.ndim != 2 or observations.shape[1] != 56
            or len(observations) < 2 or not np.isfinite(observations).all()):
        raise ValueError("ONNX parity requires at least two finite raw float32 obs56 rows")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    errors = {}
    with torch.inference_mode():
        for label, obs in (("batch_1", observations[:1]), ("dynamic", observations)):
            expected = policy(torch.from_numpy(obs)).numpy()
            actual, = session.run(["actions"], {"obs56": obs})
            if actual.shape != (len(obs), 2) or actual.dtype != np.float32:
                raise ValueError(f"{path}: invalid physical actions for {label}")
            error = float(np.max(np.abs(actual - expected)))
            if not error <= PARITY_TOL:
                raise ValueError(f"{path}: ONNX parity failed for {label}, max_abs_err={error:.9g}")
            errors[f"max_abs_err_{label}"] = error
    return errors


def export_students(root: Path, rows: list[dict], observations: np.ndarray) -> None:
    """Publish only audited exports and add each receipt to its training row."""
    students = [row for row in rows if row["model"] in TEACHERS]
    if len(students) != 10 or {(row["model"], row["seed"]) for row in students} != {
        (model, seed) for model in TEACHERS for seed in range(5)
    }:
        raise ValueError("expected both final Students for each of the five seeds")
    outputs = [Path(row["checkpoint"]).with_suffix(".onnx") for row in students]
    expected = {root / path for path in outputs}
    if len(expected) != 10 or set(root.rglob("*.onnx")) - expected:
        raise ValueError("unexpected ONNX files under the E3 run directory")

    for row, output in zip(students, outputs, strict=True):
        checkpoint = root / row["checkpoint"]
        if file_sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"{checkpoint}: checkpoint SHA-256 mismatch before ONNX export")
        policy = RawObsPolicy.from_checkpoint(checkpoint)
        if policy.masked_obs_indices != E3_MASK:
            raise ValueError(f"{checkpoint}: CCR06-03 export requires obs56 mask [3]")
        with TemporaryDirectory(prefix=".export-", dir=checkpoint.parent) as temp:
            staged = Path(temp) / "policy.tmp"
            policy.export_onnx(staged)
            errors = audit_onnx(policy, staged, observations)
            digest = file_sha256(staged)
            if file_sha256(checkpoint) != row["checkpoint_sha256"]:
                raise ValueError(f"{checkpoint}: checkpoint SHA-256 changed during ONNX export")
            staged.replace(root / output)
        row["onnx"] = dict(path=output.as_posix(), sha256=digest, **errors)

    if set(root.rglob("*.onnx")) != expected:
        raise ValueError("ONNX output inventory differs from the ten audited exports")
