import json
from pathlib import Path

import numpy as np
import pytest

from experiments.e3_distillation import write_e3_norm as writer
from ml.dataset.schema import file_sha256
from ml.models.e3_inputs import load_privileged_norm, transform_neighbors, transform_scan360
from tools import dod


def test_official_writer_checks_prereg_before_any_output(tmp_path, monkeypatch):
    dataset = tmp_path / "data/d2"
    monkeypatch.setattr(writer, "THESIS", tmp_path)
    calls = []

    def blocked(*, require_empty):
        calls.append(require_empty)
        raise ValueError("prereg refused")

    monkeypatch.setattr(writer, "check_ccr06_prereg", blocked)
    with pytest.raises(ValueError, match="prereg refused"):
        writer.write_privileged_norm()
    assert calls == [True] and not list(tmp_path.iterdir())

    hashes = {}
    for split, mm in (("train", [100, 1100, 2100, 6000]), ("val", [5900]), ("test", [5500])):
        path = dataset / split / "shard_000.npz"
        path.parent.mkdir(parents=True)
        scan = np.full((1, 360), 6000, dtype=np.uint16)
        scan[0, :len(mm)] = mm
        neighbors = np.zeros((1, 9, 6), dtype=np.float32)
        neighbors[0, :4] = [[0, 2, 4, 6, 1, 0], [2, 4, 6, 8, 4, 1],
                            [99, 99, 99, 99, 5, 1], [99, 99, 99, 99, -1, 1]]
        np.savez(path, scan360=scan, nbrs_all=neighbors)
        if split == "train":
            hashes[path.relative_to(dataset).as_posix()] = file_sha256(path)
    manifest = dataset / "manifest.json"
    manifest.write_text(json.dumps({"file_sha256": hashes}), encoding="utf-8")
    provenance = {"execution_commit": "test", "manifest_sha256": file_sha256(manifest)}

    def checked(*, require_empty):
        assert require_empty and not (tmp_path / "runs").exists()
        calls.append(require_empty)
        return provenance, {}

    monkeypatch.setattr(writer, "check_ccr06_prereg", checked)
    shard = dataset / "train/shard_000.npz"
    original = shard.read_bytes()
    shard.write_bytes(original + b"tampered")
    with pytest.raises(ValueError, match="frozen input SHA-256 mismatch"):
        writer.write_privileged_norm()
    assert not (tmp_path / "runs").exists()
    shard.write_bytes(original)

    output = writer.write_privileged_norm()
    assert calls == [True, True, True, True]
    assert output == tmp_path / "runs/e3/norm_privileged.json"
    norm = load_privileged_norm(output, file_sha256(output))
    assert norm["provenance"] == provenance
    assert norm["scan360"]["count"] == 3
    np.testing.assert_allclose(norm["scan360"]["mean"], 1.1, rtol=0, atol=1e-14)
    np.testing.assert_allclose(norm["scan360"]["std"], np.sqrt(2 / 3), rtol=0, atol=1e-14)
    assert norm["nbrs_all"] == {"count": 2, "mean": [1, 3, 5, 7], "std": [1] * 4}


def test_rejects_modified_frozen_input_or_occupied_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "THESIS", tmp_path)
    monkeypatch.setattr(dod, "THESIS", tmp_path)
    read_bytes = Path.read_bytes
    frozen = dod.REPO / "thesis/data/d2/norm.json"

    def modified(path):
        original = read_bytes(path)
        return original + b"\n" if path == frozen else original

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", modified)
        with pytest.raises(ValueError, match="intrarea D2 înghețată.*norm.json"):
            writer.write_privileged_norm()
    assert not list(tmp_path.iterdir())

    for name in ("runs/e3", "runs/e3_draft", "results/e3-draft"):
        occupied = tmp_path / name
        occupied.mkdir(parents=True)
        with pytest.raises(ValueError, match=f"Destinația oficială există deja: {name}"):
            writer.write_privileged_norm()
        assert not list(occupied.iterdir())
        occupied.rmdir()


def test_scan_float32_meters_saturation_channels_and_front_alignment():
    scan = np.full((2, 360), 1000, dtype=np.uint16)
    front = [355, 356, 357, 358, 359, 0, 1, 2, 3, 4]
    scan[:, front] = [500, 1000, 1500, 2000, 2500, 6000, 3000, 3500, 5999, 6000]
    scan[1, 5] = 250
    channels = transform_scan360(scan, {"count": 1, "mean": 1.0, "std": 0.5})
    assert channels.dtype == np.float32 and channels.shape == (2, 2, 360)
    np.testing.assert_allclose(channels[0, 0, :10], [-1, 0, 1, 2, 3, 0, 4, 5, 9.998, 0], atol=1e-6)
    np.testing.assert_array_equal(channels[0, 1, :10], [0, 0, 0, 0, 0, 1, 0, 0, 0, 1])
    np.testing.assert_array_equal(channels[0, :, 10:], 0)
    assert channels[1, 0, 10] == -1.5


def test_neighbors_rank_validity_one_hot_relevant_and_zero_padding():
    raw = np.array([[[3, 6, 9, 12, rank, relevant] for rank, relevant in
                     [(0, 1), (1, 0), (2, 1), (3, 0), (4, 1), (5, 1), (-1, 1)]]], dtype=np.float32)
    raw[0, 0, :4] = np.nan
    features, mask = transform_neighbors(raw, {"count": 1, "mean": [1, 2, 3, 4], "std": [2, 4, 2, 4]})
    assert features.shape == (1, 7, 9) and features.dtype == np.float32
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [[True, False, False, False, False, True, True]])
    np.testing.assert_array_equal(features[mask], 0)
    np.testing.assert_array_equal(features[~mask][:, :4], [[1, 1, 3, 2]] * 4)
    np.testing.assert_array_equal(features[~mask][:, 4:8], np.eye(4))
    np.testing.assert_array_equal(features[~mask][:, 8], [0, 1, 0, 1])


def test_rejects_mismatched_privileged_norm_sha256(tmp_path):
    path = tmp_path / "norm_privileged.json"
    path.write_text('{"provenance": {}}', encoding="utf-8")
    recorded = file_sha256(path)
    assert load_privileged_norm(path, recorded) == {"provenance": {}}
    path.write_text('{"provenance": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_privileged_norm(path, recorded)
