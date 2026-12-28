"""Check the frozen ROS fixtures and the recorded G9 execution evidence."""

import copy
import importlib.util
import json

import pytest

from tools import dod


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def fixtures():
    historical = dod._ccr09_historical_artifacts(dod.CCR09_RUN_ROOT)
    return dod._ccr09_ros_fixtures(historical)


def test_python_reference_replays_from_audited_inputs(fixtures):
    package = dod.REPO / dod.CCR09_ROS_PACKAGE
    spec = importlib.util.spec_from_file_location("ccr09_ros_reference", package / "test/reference.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    assert (reference.FIXTURES / reference.REFERENCE).read_bytes() == reference.reference_bytes(dod.CCR09_RUN_ROOT)
    assert fixtures["mlp_k20_s0.onnx"] == dod.CCR09_MLP_FIXTURE_SHA256


def test_g9_report_matches_docker_evidence(fixtures):
    report = read(dod.CCR09_ROS_ROOT / "g9.json")
    dod._ccr09_ros_scope(report["execution_commit"])
    dod._ccr09_ros_check_report(dod.CCR09_ROS_ROOT, report, fixtures)


@pytest.mark.parametrize("outliers", [1, 101])
def test_g9_rejects_misses_and_p99_at_limit(outliers):
    report = read(dod.CCR09_ROS_ROOT / "g9.json")
    samples = read(dod.CCR09_ROS_ROOT / "timing_samples.json")
    samples = copy.deepcopy(samples)
    if outliers == 1:
        samples["samples_ns"]["mlp"] = [1000] * 9999 + [20_000_001]
        stats = {"median_ns": 1000, "p95_ns": 1000, "p99_ns": 1000,
                 "max_ns": 20_000_001, "misses_over_20_ms": 1, "strict_max_below_1_ms": False}
    else:
        samples["samples_ns"]["mlp"] = [1000] * (10_000 - outliers) + [1_000_000] * outliers
        stats = {"median_ns": 1000, "p95_ns": 1000, "p99_ns": 1_000_000,
                 "max_ns": 1_000_000, "misses_over_20_ms": 0, "strict_max_below_1_ms": False}
    report["timing"]["modes"]["mlp"] = stats
    with pytest.raises(ValueError, match="timing gate failed for mlp"):
        dod._ccr09_ros_timing(report, samples)
