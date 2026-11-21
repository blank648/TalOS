from pathlib import Path

import pytest
import yaml


def config(name):
    path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml"
    return yaml.safe_load(path.read_text())


def test_vehicle():
    robot = config("robot")
    assert robot["wheelbase_L"] == 0.180
    assert robot["wheelbase_L_sdf"] == 0.179
    assert robot["x_chassis_from_base"] == robot["wheelbase_L"] / 2
    assert robot["x_chassis_from_base_sdf"] == robot["wheelbase_L_sdf"] / 2
    assert robot["footprint"] == {"frame": "chassis", "length": 0.259, "width": 0.223}
    assert robot["delta_max_cmd"] == 0.4614
    assert robot["v_max_fwd"] == 0.50
    assert robot["v_eps"] == 0.02
    assert robot["tau_v"] == 0.30
    assert robot["dt"] == 0.02
    assert robot["steer_rate_max"] == 0
    assert robot["steer_gain"] == 1


def test_stop_line():
    robot, world = config("robot"), config("intersection")
    assert world["sigma_max"] == config("sim")["sigma_max"] == 0.15
    assert world["t_d"] == 0.04
    assert world["e_pos"] == 0.05
    stopping_speed = (1 + world["sigma_max"]) * robot["v_max_fwd"]
    distance = stopping_speed * (world["t_d"] + robot["tau_v"]) + world["e_pos"]
    assert world["d_line"] == pytest.approx(0.2455, abs=1e-4)
    assert distance == pytest.approx(0.2455, abs=1e-4)


def test_turn_radii():
    world = config("intersection")
    b, w = world["b"], world["w"]
    assert b - w / 2 == pytest.approx(1.15, abs=1e-6)
    assert world["R_right"] == pytest.approx(b - w / 2)
    assert world["R_left"] == pytest.approx(b + w / 2)
    assert world["R_traseu_min"] >= 1.15
    assert min(world["R_right"], world["R_left"]) >= world["R_traseu_min"]


def test_lidar_and_clock():
    lidar, sim = config("lidar"), config("sim")
    assert lidar["T_base_to_laser"] == {"x_l": 0.090, "y_l": 0, "psi_l": 0}
    assert lidar["rate_hz"] == 10
    assert sim["tick_hz"] == 5 * lidar["rate_hz"] == 50
    assert sim["dt"] == 1 / sim["tick_hz"] == config("robot")["dt"]
    assert lidar["num_rays"] == 360
    assert lidar["fov_deg"] == 360.0
    assert lidar["r_min"] == 0.05
    assert lidar["r_max"] == 6.0
    assert lidar["sigma_r"] == 0.01


def test_seed_bases():
    bases = config("sim")["seed_bases"]
    assert bases == {
        "train": 1_000_000,
        "val": 2_000_000,
        "test": 3_000_000,
        "heldout_n10": 4_000_000,
        "rollout_eval": 9_000_000,
    }
    assert len(set(bases.values())) == len(bases)
