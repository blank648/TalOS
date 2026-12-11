"""Exercise the C3-04 exporter on a checkout without training artifacts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from ml.models.policy import PolicyNet, RawObsPolicy


THESIS = Path(__file__).resolve().parents[2]
TOL = 1e-5


@pytest.fixture
def checkpoint(tmp_path):
    model = PolicyNet()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        # Both coordinates affect the unwrapped model. The export must preserve only obs56[0].
        model.layers[0].weight[0, [0, 3]] = 1
        model.layers[0].bias[0] = 1
        model.layers[2].weight[0, 0] = 0.5
        model.layers[4].weight[:, 0] = torch.tensor([1.0, -0.5])
    norm = {
        "mean": np.linspace(-1, 1, 56).tolist(),
        "std": [0.25, 0.5, 0.75, 0.0] + [1.0] * 52,
        "v_max": 0.4,
        "delta_max": 0.6,
    }
    path = tmp_path / "policy.pt"
    torch.save({"model_state_dict": model.state_dict(), "norm": norm,
                "masked_obs_indices": [3], "obs_transform_version": "zscore-mask-v1"}, path)
    return path, norm


def _export(checkpoint, output, *options):
    return subprocess.run([sys.executable, "-m", "ml.export_onnx", str(checkpoint), str(output), *map(str, options)],
                          cwd=THESIS, capture_output=True, text=True, timeout=60)


def test_export_cli_and_parity(checkpoint, tmp_path):
    path, norm = checkpoint
    output = tmp_path / "export" / "policy.onnx"
    refs = tmp_path / "cases.json"
    raw = np.tile(np.array(norm["mean"], dtype=np.float32), (4, 1))
    raw[:, 0] += [-0.125, 0.0, 0.125, 0.25]
    raw[:, 3] += [1.0, -1.0, 4.0, -2.0]
    observations = tmp_path / "obs56.npy"
    np.save(observations, raw)
    result = _export(path, output, "--observations", observations, "--reference-cases", refs)
    assert result.returncode == 0, result.stderr

    meta = json.loads(output.with_suffix(".json").read_text())
    assert 0 <= meta.pop("max_abs_err") <= TOL
    assert meta == {"checkpoint": path.as_posix(),
                    "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "onnx_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    "obs_transform_version": "zscore-mask-v1", "masked_obs_indices": [3],
                    "norm": norm, "actions_physical": True}

    graph = onnx.load(output)
    onnx.checker.check_model(graph)
    assert next(item.version for item in graph.opset_import if item.domain == "") == 17
    assert [item.name for item in graph.graph.input] == ["obs56"]
    assert [item.name for item in graph.graph.output] == ["actions"]

    with torch.inference_mode():
        expected = RawObsPolicy.from_checkpoint(path)(torch.from_numpy(raw)).numpy()
    reference = json.loads(refs.read_text())
    assert reference["onnx_sha256"] == meta["onnx_sha256"]
    np.testing.assert_array_equal([row["obs56"] for row in reference["cases"]], raw)
    np.testing.assert_array_equal([row["expected_actions"] for row in reference["cases"]], expected)

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])

    def run(obs):
        return session.run(["actions"], {"obs56": obs})[0]

    actual = run(raw)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=TOL)
    np.testing.assert_allclose(run(raw[:1]), expected[:1], rtol=0, atol=TOL)
    changed_masked = raw.copy()
    changed_masked[:, 3] += 50
    np.testing.assert_array_equal(run(changed_masked), actual)
    changed_active = raw.copy()
    changed_active[:, 0] -= 0.0625
    assert np.all(np.max(np.abs(run(changed_active) - actual), axis=1) > TOL)


def test_export_rejects_insensitive_model(checkpoint, tmp_path):
    path, _ = checkpoint
    state = torch.load(path, weights_only=True)
    state["model_state_dict"]["layers.0.weight"][:, 0] = 0
    torch.save(state, path)
    output = tmp_path / "policy.onnx"
    result = _export(path, output)
    assert result.returncode != 0
    assert "insensitive to obs56[0]" in result.stderr
    assert not output.exists()
    assert not output.with_suffix(".json").exists()
