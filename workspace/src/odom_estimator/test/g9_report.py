"""Record G9 test, parity and timing evidence from the Humble runner."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys


def json_file(path):
    return json.loads(path.read_bytes())


def package_version(package):
    return subprocess.check_output(["dpkg-query", "-W", "-f=${Version}", package], text=True)


def test_counts(path):
    match = re.search(r"Summary:\s+(\d+) tests?, (\d+) errors?, (\d+) failures?, (\d+) skipped",
                      path.read_text())
    if not match:
        raise ValueError(f"No colcon summary in {path.name}")
    return dict(zip(("tests", "errors", "failures", "skipped"), map(int, match.groups())))


def timing_statistics(values):
    ordered = sorted(values)

    def percentile(fraction):
        return ordered[math.ceil(fraction * len(ordered)) - 1]

    return {
        "median_ns": statistics.median(ordered),
        "p95_ns": percentile(0.95),
        "p99_ns": percentile(0.99),
        "max_ns": ordered[-1],
        "misses_over_20_ms": sum(value > 20_000_000 for value in ordered),
        "strict_max_below_1_ms": ordered[-1] < 1_000_000,
    }


def main(fixtures):
    root = Path(os.environ["CCR09_ROS_EVIDENCE"])
    total = test_counts(root / "test-result.log")
    odom = test_counts(root / "odom-test-result.log")
    timing = json_file(root / "timing_samples.json")
    smoke = (root / "smoke.log").read_text()
    hz = re.search(r"/talos/obs\s+rate\s*=\s*([\d.]+)\s*Hz", smoke)
    if not hz:
        raise ValueError("Missing /talos/obs rate in smoke output")
    report = {
        "schema": "ccr09-04/1",
        "label": "E4-SIM — synthetic pre-hardware evaluation.",
        "execution_commit": os.environ["CCR09_EXECUTION_COMMIT"],
        "runtime": {
            "docker_image_id": os.environ["CCR09_DOCKER_IMAGE"],
            "architecture": platform.machine(),
            "kernel": platform.release(),
            "os": platform.freedesktop_os_release()["PRETTY_NAME"],
            "ros_distro": os.environ["ROS_DISTRO"],
            "rclcpp": package_version("ros-humble-rclcpp"),
            "rmw": os.environ.get("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp"),
            "python": platform.python_version(),
            "compiler": subprocess.check_output(["c++", "-dumpfullversion"], text=True).strip(),
            "onnxruntime": timing["ort"],
            "build_type": "Release",
        },
        "colcon": {"all": total, "odom": odom, "historical_tests": total["tests"] - odom["tests"]},
        "smoke": {"passed": "[smoke] PASS" in smoke, "obs_hz": float(hz.group(1))},
        "parity": json_file(root / "parity.json"),
        "live_chain": json_file(root / "live_chain.json"),
        "timing": {
            "source": "validation_21000000.npz",
            "scope": "stamped command and IMU ingestion, reduction, estimate, and pose integration",
            "warm_up": timing["warm_up"],
            "timed_ticks": timing["timed_ticks"],
            "modes": {mode: timing_statistics(values) for mode, values in timing["samples_ns"].items()},
        },
        "fixture_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(fixtures.iterdir())},
        "evidence_sha256": {name: sha256((root / name).read_bytes()).hexdigest() for name in (
            "build.log", "test.log", "test-result.log", "odom-test-result.log", "smoke.log",
            "parity.json", "live_chain.json", "timing_samples.json",
        )},
    }
    (root / "g9.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
