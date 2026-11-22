"""Analytical geometry checks and parity with the standalone C++ caller."""

import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

import talos_py as geo


ORIGIN = (0.0, 0.0, 0.0)


def test_wall_and_beam_orientation():
    pose = geo.Pose2D(1, -2, math.pi / 2)
    wall = geo.Segment2D(-1, -1, 3, -1)
    scan = geo.raycast(pose, [wall], [])
    assert scan.shape == (360,)
    assert scan.dtype in (np.float32, np.float64)
    assert scan[0] == pytest.approx(1.0, abs=1e-6)
    assert scan[45] == pytest.approx(math.sqrt(2))
    assert scan[180] == 6.0
    # Positive beam angles turn towards the robot's left.
    left_wall = geo.Segment2D(0, -2.2, 0, -1.8)
    scan = geo.raycast(pose, [left_wall], [])
    assert scan[90] == pytest.approx(1.0)
    assert scan[270] == 6.0


def test_rotated_obb_and_nearest_hit():
    box = geo.OBB2D(2, 0, math.pi / 4, 1, 0.4)
    expected = 2 - 0.2 * math.sqrt(2)
    np.testing.assert_allclose(geo.raycast(ORIGIN, [], [box])[0], expected, atol=1e-6)
    scan = geo.raycast(ORIGIN, [(3, -1, 3, 1), (1, -1, 1, 1)], [box])
    assert scan[0] == pytest.approx(1.0)
    assert geo.raycast((2, 0, 0), [], [box])[0] == pytest.approx(2 - expected)


def test_blind_zone_range_limits_and_empty_scene():
    np.testing.assert_array_equal(geo.raycast(ORIGIN, [], []), np.full(360, 6.0))
    for x, expected in [(0.099, 3.0), (0.1, 0.1), (0.5, 0.5), (3.1, 3.0)]:
        scan = geo.raycast(ORIGIN, [(x, -1, x, 1)], [], r_min=0.1, r_max=3)
        assert scan[0] == pytest.approx(expected)
    scan = geo.raycast(ORIGIN, [(0.01, -1, 0.01, 1), (1, -1, 1, 1)], [])
    assert scan[0] == 6


def test_minimum_composition():
    phys = np.linspace(0.05, 6, 360, dtype=np.float32)
    virt = phys[::-1]
    np.testing.assert_array_equal(geo.compose_scan(phys, virt), np.minimum(phys, virt))


def test_every_beam_belongs_to_one_half_open_sector():
    for ray in range(360):
        scan = np.full(360, 8.0)
        scan[ray] = 1
        expected = np.full(36, 5.0)
        expected[((ray + 5) // 10) % 36] = 1
        np.testing.assert_array_equal(geo.decimate36(scan, r_max=5), expected)


def test_resample_filters_ranges_and_merges_bins():
    ranges = [2, 1, np.nan, np.inf, -np.inf, 0.049, 6.01, 0.05, 6]
    scan = geo.resample_to_360(ranges, math.radians(-0.2), math.radians(0.4))
    expected = np.full(360, 6.0)
    expected[0], expected[3] = 1, 0.05
    np.testing.assert_array_equal(scan, expected)
    # Clockwise partial scan, including an exact half-degree boundary.
    scan = geo.resample_to_360([1, 2, 3], math.radians(0.5), -math.radians(1))
    assert (scan[1], scan[0], scan[359]) == (1, 2, 3)


def test_half_degree_ties_take_the_counterclockwise_bin():
    for lower in range(-360, 360):
        edge = math.radians(lower + 0.5)
        before = math.nextafter(edge, -math.inf)
        assert geo.resample_to_360([1], before, 0)[lower % 360] == 1
        assert geo.resample_to_360([1], edge, 0)[(lower + 1) % 360] == 1


def test_native_parity_on_1000_scenes():
    executable = Path(__file__).resolve().parents[2] / "build/talos_core/geometry_reference"
    rng = np.random.default_rng(20261122)
    records, python_results = [], []
    for _ in range(1000):
        pose = rng.uniform(-3, 3, 3)
        segments = rng.uniform(-4, 4, (rng.integers(0, 8), 4))
        boxes = rng.uniform(-3, 3, (rng.integers(0, 5), 5))
        boxes[:, 3:] = rng.uniform(0.1, 1.2, (len(boxes), 2))
        fields = [*pose, len(segments), len(boxes), *segments.flat, *boxes.flat]
        records.append(" ".join(map(str, fields)))

        scan = geo.raycast(pose, segments, boxes)
        combined = geo.compose_scan(geo.raycast(pose, segments, []), geo.raycast(pose, [], boxes))
        sectors = geo.decimate36(combined)
        bins = geo.resample_to_360(combined, pose[2], -0.013)
        python_results.append(np.concatenate([scan, combined, sectors, bins]))

    proc = subprocess.run([executable], input="\n".join(records).encode(), capture_output=True, check=True)
    expected = np.asarray(python_results)
    native = np.frombuffer(proc.stdout, dtype=np.float64).reshape(expected.shape)
    np.testing.assert_allclose(expected, native, rtol=0, atol=1e-6)
