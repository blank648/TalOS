"""Normative FRAMES-1 and VEH-1 parameters for the simulator."""

from dataclasses import dataclass
from pathlib import Path

import yaml


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@dataclass(frozen=True, slots=True)
class VehicleParams:
    wheelbase_L: float
    x_chassis_from_base: float
    footprint: tuple[float, float]
    delta_max_cmd: float
    v_max_fwd: float
    v_eps: float
    tau_v: float
    steer_gain: float
    dt: float
    sigma_max: float
    slip_gain: float
    sigma_vx: float
    sigma_vy: float
    sigma_omega_z: float


def load_vehicle_params(config_dir: Path = CONFIG_DIR) -> VehicleParams:
    """Load the vehicle geometry, dynamics and observation noise."""
    robot = yaml.safe_load((config_dir / "robot.yaml").read_text(encoding="utf-8"))
    sim = yaml.safe_load((config_dir / "sim.yaml").read_text(encoding="utf-8"))
    if robot["dt"] != sim["dt"]:
        raise ValueError("robot.yaml and sim.yaml must use the same dt")

    footprint = robot["footprint"]
    return VehicleParams(
        wheelbase_L=robot["wheelbase_L"],
        x_chassis_from_base=robot["x_chassis_from_base"],
        footprint=(footprint["length"], footprint["width"]),
        delta_max_cmd=robot["delta_max_cmd"],
        v_max_fwd=robot["v_max_fwd"],
        v_eps=robot["v_eps"],
        tau_v=robot["tau_v"],
        steer_gain=robot["steer_gain"],
        dt=sim["dt"],
        sigma_max=sim["sigma_max"],
        slip_gain=sim["slip_gain"],
        sigma_vx=sim["sigma_vx"],
        sigma_vy=sim["sigma_vy"],
        sigma_omega_z=sim["sigma_omega_z"],
    )
