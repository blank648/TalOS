"""Ordered CPU rollouts for the frozen E3-SIM checkpoints."""

from concurrent.futures import Executor
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import repeat
from pathlib import Path

import numpy as np
import torch

from experiments.e1_curriculum.eval_shield_sim2d import ShieldedPolicy
from ml.dataset.schema import file_sha256
from ml.eval.rollout import _finish_time, _fixed_policy, _ModelPolicy
from ml.models.e3_inputs import E3_MASK, PrivilegedNorm, transform_neighbors, transform_scan360
from ml.models.e3_models import Teacher1a, Teacher1b
from ml.models.policy import (
    OBS_TRANSFORM_VERSION, Normalization, PolicyNet, denormalize_actions,
)
from ml.train_e3 import _verified_checkpoint
from sim2d.e3_adapter import _E3Predictor, _run_e3_episode
from sim2d.params import load_vehicle_params
from sim2d.scenario import sample_scenario
from sim2d.sim import PolicyContext, PolicyFn, Status, run_episode
from sim2d.vehicle import VehicleState


MODELS = ("BC", "T1a", "T1b", "S←1a", "S←1b")
POLICY_SEEDS = tuple(range(5))
MODES = ("passthrough", "aegis_z1_follow")
UPDATE = 3603
LOT_SIZES = {("rollout_eval", 2): 50, ("rollout_eval", 5): 50, ("heldout_n10", 10): 80}
type Lot = tuple[str, int]
type Lots = dict[Lot, list[tuple[int, int]]]


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    sha256: str
    receipt: dict


def init_worker(
    checkpoints: dict[tuple[str, int], Checkpoint], norm: Normalization, privileged: PrivilegedNorm,
) -> None:
    global _checkpoints, _norm, _privileged
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    _checkpoints, _norm, _privileged = checkpoints, norm, privileged


@torch.no_grad()
def _predict_privileged(
    teacher: Teacher1a, norm: Normalization, privileged: PrivilegedNorm,
    ego: np.ndarray, scan_mm: np.ndarray, neighbors: np.ndarray,
) -> tuple[float, float]:
    scan = transform_scan360(scan_mm, privileged["scan360"])
    features, mask = transform_neighbors(neighbors, privileged["nbrs_all"])
    raw = teacher(*(torch.from_numpy(value).unsqueeze(0) for value in (ego, scan, features, mask)))
    v, delta = denormalize_actions(raw[0], norm).tolist()
    return v, delta


@torch.no_grad()
def _predict_observable(
    teacher: Teacher1b, norm: Normalization, _state: VehicleState,
    obs56: np.ndarray, _context: PolicyContext,
) -> tuple[float, float]:
    raw = teacher(torch.tensor(obs56, dtype=torch.float32, device="cpu").unsqueeze(0))
    v, delta = denormalize_actions(raw[0], norm).tolist()
    return v, delta


@lru_cache(maxsize=1)
def _load_policy(model: str, seed: int) -> PolicyFn | _E3Predictor:
    source = _checkpoints[model, seed]
    if model == "BC":
        if file_sha256(source.path) != source.sha256:
            raise ValueError(f"{source.path}: changed BC checkpoint")
        # Use the same PolicyNet wrapper and arithmetic as CCR-05 and C3-02.
        policy = _fixed_policy(source.path, source.sha256)
        if (policy.dtype, policy.norm, policy.masked_obs_indices) != (torch.float32, _norm, E3_MASK):
            raise ValueError(f"{source.path}: unexpected BC inference metadata")
        return policy

    constructors = {"T1a": Teacher1a, "T1b": Teacher1b}
    network = constructors[model](_norm) if model in constructors else PolicyNet()
    _verified_checkpoint(source.path, source.receipt, _norm, network)
    network.eval()
    if isinstance(network, Teacher1a):
        return partial(_predict_privileged, network, _norm, _privileged)
    if isinstance(network, Teacher1b):
        return partial(_predict_observable, network, _norm)
    return _ModelPolicy(network, _norm, E3_MASK)


def _replay(scenario_id: tuple[int, int], model: str, seed: int, mode: str) -> dict:
    n_agents, episode_seed = scenario_id
    scenario = sample_scenario(episode_seed, n_agents)
    policy = _load_policy(model, seed)
    if model == "T1a":
        def wrap(private_policy: PolicyFn) -> PolicyFn:
            nonlocal shield
            shield = ShieldedPolicy(private_policy, mode)
            return shield

        shield = None
        result = _run_e3_episode(scenario, policy, wrap_policy=wrap)
        assert shield is not None
    else:
        shield = ShieldedPolicy(policy, mode)
        result = run_episode(scenario, policy_fn=shield)
    return dict(
        n_agents=len(result.scenario.agents), seed=result.scenario.episode_seed,
        physical_success=result.success, admissibility_violation=not result.admitted,
        deadlock=result.deadlock, timeout=Status.TIMEOUT in result.outcomes.values(),
        first_contact=result.first_contact, finish_time=_finish_time(result, load_vehicle_params().dt),
        veto_ticks=shield.veto_ticks, active_ticks=shield.active_ticks,
    )


def evaluate_lot(
    scenario_ids: list[tuple[int, int]], *, model: str, seed: int, mode: str, executor: Executor,
) -> list[dict]:
    """Evaluate every supplied ID directly and return rows in submission order."""
    return list(executor.map(_replay, scenario_ids, repeat(model), repeat(seed), repeat(mode), chunksize=2))


def verify_bc_checkpoint(path: Path, seed: int, norm: Normalization) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(regime="Uniform", seed=seed, update=UPDATE, norm=norm, masked_obs_indices=E3_MASK,
                    obs_transform_version=OBS_TRANSFORM_VERSION)
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{path}: unexpected Uniform checkpoint metadata")
    if any(weight.dtype != torch.float32 for weight in checkpoint["model_state_dict"].values()):
        raise ValueError(f"{path}: expected FP32 weights")
