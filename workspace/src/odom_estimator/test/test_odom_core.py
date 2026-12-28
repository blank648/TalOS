"""Run numerical and temporal contracts through the production C++ estimator."""

import json
import os
from pathlib import Path
import subprocess


DRIVER = os.environ["ODOM_CONTRACT_DRIVER"]
FIXTURES = Path(__file__).with_name("fixtures")


def test_exact_windows_residuals_twist_and_pose():
    result = json.loads(subprocess.check_output([DRIVER, "parity", FIXTURES], text=True))
    assert result["exact_windows"] == 3964
    assert result["residual_windows_per_model"] == 1212
    assert result["ticks_per_mode"] == 2000
    assert set(result["modes"]) == {"nominal", "ridge", "mlp"}
    assert all(0 <= error <= 1e-5 for errors in result["modes"].values() for error in errors.values())


def test_causal_warmup_gap_recovery_and_finite_fallback():
    subprocess.run([DRIVER, "causality"], check=True)
