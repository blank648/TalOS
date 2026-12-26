"""Evaluate D3 checkpoints on the frozen WORLD-1 and topology scenarios."""

from dataclasses import asdict, dataclass
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import torch

from experiments.e1_curriculum.eval_shield_sim2d import ShieldedPolicy
from ml.eval.rollout import _finish_time
from ml.eval.topo_rollout import MASK, PASSTHROUGH, SHIELDED, _EvaluationSimulation
from ml.models.policy import OBS_TRANSFORM_VERSION, PolicyNet, RawObsPolicy
from sim2d.params import load_vehicle_params
from sim2d.scenario import Scenario
from sim2d.sim import Status, run_episode
from sim2d.topo_scenarios import TopologyScenario
from sim2d.topo_sim import diagnostic_deadline, primary_deadline


@dataclass(frozen=True)
class Checkpoint:
    regime: str
    seed: int
    update: int
    path: Path
    sha256: str


@cache
def load_policy(source: Checkpoint, norm_path: Path, norm_digest: str) -> RawObsPolicy:
    """Verify the checkpoint and normalization bytes before loading CPU FP32 weights."""
    norm_bytes = norm_path.read_bytes()
    if sha256(norm_bytes).hexdigest() != norm_digest:
        raise ValueError(f"D3 normalization SHA-256 mismatch: {norm_path}")
    norm = json.loads(norm_bytes)
    weights = source.path.read_bytes()
    if sha256(weights).hexdigest() != source.sha256:
        raise ValueError(f"E1-topo checkpoint SHA-256 mismatch: {source.path}")
    checkpoint = torch.load(BytesIO(weights), map_location="cpu", weights_only=True)
    metadata = dict(regime=source.regime, seed=source.seed, update=source.update, norm=norm,
                    masked_obs_indices=MASK, obs_transform_version=OBS_TRANSFORM_VERSION)
    if any(checkpoint.get(key) != value for key, value in metadata.items()):
        raise ValueError(f"E1-topo checkpoint metadata mismatch: {source.path}")
    with torch.device("meta"):
        model = PolicyNet()
    model.load_state_dict(checkpoint["model_state_dict"], assign=True)
    if any(parameter.device.type != "cpu" or parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError(f"Expected a CPU FP32 checkpoint: {source.path}")
    return RawObsPolicy(model, norm, MASK).requires_grad_(False).eval()


def _world1(scenario: Scenario, mode: str, policy: RawObsPolicy) -> dict:
    def command(_state, observation, _context):
        return policy(torch.tensor(observation, device="cpu", dtype=torch.float32)).tolist()

    controller = ShieldedPolicy(command, mode)
    result = run_episode(scenario, policy_fn=controller)
    statuses = result.outcomes.values()
    return dict(
        physical_success=result.success, collision=Status.COLLIDED in statuses,
        deadlock=result.deadlock, timeout=Status.TIMEOUT in statuses, first_contact=result.first_contact,
        finish_time=_finish_time(result, load_vehicle_params().dt),
        admissibility_violation=not result.admitted, active_ticks=controller.active_ticks,
        veto_ticks=controller.veto_ticks,
    )


def _topology(scenario: TopologyScenario, mode: str, policy: RawObsPolicy, deadline: int) -> dict:
    sim = _EvaluationSimulation(scenario, mode, policy)
    short = None
    if scenario.topology == "topo_5way":
        short_limit = diagnostic_deadline(scenario.topology, len(scenario.agents))
        short = dict(deadline_s=short_limit, **asdict(sim._advance(short_limit)))
    row = dict(
        **asdict(sim._advance(deadline)), admissibility_violation=sim.admission_failure is not None,
        active_ticks=sim.active_ticks, veto_ticks=sim.veto_ticks,
    )
    if short is not None:
        row["short_deadline"] = short
    return row


@torch.no_grad()
def evaluate_scenario(scenario: Scenario | TopologyScenario, mode: str, policy: RawObsPolicy) -> dict:
    """Measure policy outcomes and take the 5-way snapshot on the primary trajectory."""
    if mode not in (PASSTHROUGH, SHIELDED) or policy is None or any(module.training for module in policy.modules()):
        raise ValueError("E1-topo requires a PyTorch policy in eval mode and a frozen evaluation mode")
    world1 = isinstance(scenario, Scenario)
    topology = "topo_4way" if world1 else scenario.topology
    n = len(scenario.agents)
    if (world1 and n not in (2, 5, 10)) or (not world1 and (topology not in ("topo_3way", "topo_5way")
                                                         or n not in (2, 5))):
        raise ValueError(f"Unsupported E1-topo scenario: {topology} N={n}")
    deadline = primary_deadline(topology, n)
    row = _world1(scenario, mode, policy) if world1 else _topology(scenario, mode, policy, deadline)
    return dict(topology=topology, n_agents=n, seed=scenario.episode_seed, deadline_s=deadline, **row)
