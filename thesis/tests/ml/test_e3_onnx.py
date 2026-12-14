"""Verify CCR06-03 publishes ten checked raw-observation ONNX exports."""

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from ml import export_e3
from ml.dataset.schema import file_sha256
from ml.models.policy import OBS_TRANSFORM_VERSION, PolicyNet, RawObsPolicy
from ml.train_bc import _deterministic_training


@pytest.fixture
def student_runs(tmp_path):
    rows = []
    norm = dict(mean=[0.1] * 56, std=[0.25] * 56, v_max=0.50, delta_max=0.4614)
    with _deterministic_training():
        for family in ("a", "b"):
            for seed in range(5):
                torch.manual_seed(seed)
                base = tmp_path / f"student_1{family}_{seed}"
                base.mkdir()
                checkpoint = base / "checkpoint.pt"
                torch.save(dict(
                    model_state_dict=PolicyNet().state_dict(), norm=norm, masked_obs_indices=[3],
                    obs_transform_version=OBS_TRANSFORM_VERSION,
                ), checkpoint)
                rows.append(dict(
                    model=f"S←1{family}", seed=seed, checkpoint=checkpoint.relative_to(tmp_path).as_posix(),
                    checkpoint_sha256=file_sha256(checkpoint),
                ))
    raw = np.random.default_rng(42).standard_normal((11, 56), dtype=np.float32)
    return tmp_path, rows, raw


def test_official_export_audits_all_ten_raw_obs_policies(student_runs, monkeypatch):
    root, rows, raw = student_runs
    load = RawObsPolicy.from_checkpoint
    export = RawObsPolicy.export_onnx
    real_session = export_e3.ort.InferenceSession
    checkpoint_paths, policies, shapes = [], [], []

    def observed_load(cls, path):
        checkpoint_paths.append(path)
        return load(path)

    def observed_export(self, path):
        policies.append(self)
        assert self.masked_obs_indices == (3,)
        return export(self, path)

    class ObservedSession:
        def __init__(self, path, *args, **kwargs):
            self.session = real_session(path, *args, **kwargs)

        def run(self, names, feed):
            observations = feed["obs56"]
            shapes.append(observations.shape)
            np.testing.assert_array_equal(observations, raw[:len(observations)])
            actual, = self.session.run(names, feed)
            policy = policies[-1]
            z = (observations - np.float32(0.1)) / np.float32(0.25)
            z[:, 3] = 0
            with torch.inference_mode():
                physical = policy.model(torch.from_numpy(z)).numpy() * np.array([0.50, 0.4614], dtype=np.float32)
            np.testing.assert_allclose(actual, physical, rtol=0, atol=1e-5)
            return (actual,)

    monkeypatch.setattr(RawObsPolicy, "from_checkpoint", classmethod(observed_load))
    monkeypatch.setattr(RawObsPolicy, "export_onnx", observed_export)
    monkeypatch.setattr(export_e3.ort, "InferenceSession", ObservedSession)
    export_e3.export_students(root, rows, raw)
    assert checkpoint_paths == [root / row["checkpoint"] for row in rows]
    assert len(policies) == 10 and shapes == [(1, 56), (11, 56)] * 10
    assert set(root.rglob("*.onnx")) == {root / row["onnx"]["path"] for row in rows}
    for row in rows:
        audit = row["onnx"]
        path = root / audit["path"]
        assert file_sha256(path) == audit["sha256"]
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        assert {op.version for op in graph.opset_import if op.domain == ""} == {17}
        batch, features = graph.graph.input[0].type.tensor_type.shape.dim
        assert batch.dim_param and features.dim_value == 56
        assert 0 <= audit["max_abs_err_batch_1"] <= 1e-5
        assert 0 <= audit["max_abs_err_dynamic"] <= 1e-5


def test_rejects_onnx_parity_error_or_fixed_batch(student_runs, monkeypatch):
    root, rows, raw = student_runs
    export = RawObsPolicy.export_onnx

    def fixed_batch(self, path: Path):
        export(self, path)
        graph = onnx.load(path)
        graph.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
        onnx.save(graph, path)

    def mismatched_actions(self, path: Path):
        export(self, path)
        with torch.no_grad():
            self.model.layers[-1].bias.add_(1)

    monkeypatch.setattr(RawObsPolicy, "export_onnx", fixed_batch)
    with pytest.raises(ValueError, match="dynamic batch"):
        export_e3.export_students(root, rows, raw)
    monkeypatch.setattr(RawObsPolicy, "export_onnx", mismatched_actions)
    with pytest.raises(ValueError, match="ONNX parity failed for batch_1"):
        export_e3.export_students(root, rows, raw)
    assert not list(root.rglob("*.onnx"))
    assert not list(root.rglob(".export-*"))
    assert all("onnx" not in row for row in rows)
