"""Closed-loop SIM-1 evaluation on a fixed, expert-admitted scenario set."""

from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from multiprocessing import get_context
from numbers import Integral
from pathlib import Path
import pickle
from statistics import fmean

import numpy as np
from numpy.typing import NDArray
import torch

from ml.models.policy import Normalization, PolicyNet, denormalize_actions, normalize_obs
from sim2d.params import load_vehicle_params
from sim2d.scenario import Scenario, sample_scenario, seed_ranges
from sim2d.sim import EpisodeResult, PolicyContext, PolicyFn, Status, run_episode
from sim2d.vehicle import VehicleState


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    n_agents: int
    seed: int
    outcomes: tuple[tuple[int, Status], ...]
    admitted: bool
    success: bool
    collisions: bool
    deadlock: bool
    timeout: bool
    last_arrival_time: float | None
    normalized_time: float | None
    trajectory_sha256: str


@dataclass(frozen=True, slots=True)
class AdmittedScenario:
    scenario: Scenario
    expert: EpisodeMetrics


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Episode fractions and the mean time ratio over paired successes."""

    n_episodes: int
    success: float
    collisions: float
    deadlock: float
    timeout: float
    last_arrival_time: float | None  # Mean over the evaluated policy's successes, in seconds.
    normalized_time: float | None
    n_paired_success: int


@dataclass(frozen=True, slots=True)
class RolloutReport:
    episodes: tuple[EpisodeMetrics, ...]
    overall: AggregateMetrics
    by_n: dict[int, AggregateMetrics]


def _allowed_seeds(split: str, allow_heldout_n10: bool) -> range:
    if split != "rollout_eval" and not (split == "heldout_n10" and allow_heldout_n10):
        raise ValueError(f"split {split!r} is not enabled for rollout evaluation")
    return seed_ranges()[split]


def _episode_metrics(result: EpisodeResult, dt: float, expert: EpisodeMetrics | None = None) -> EpisodeMetrics:
    # SIM-1 reports a crossing after integrating the zero-based arrival tick.
    last_arrival = (result.ticks[-1].tick + 1) * dt if result.success else None
    expert_time = last_arrival if expert is None else expert.last_arrival_time
    ratio = last_arrival / expert_time if last_arrival is not None and expert_time is not None else None
    return EpisodeMetrics(
        n_agents=len(result.scenario.agents),
        seed=result.scenario.episode_seed,
        outcomes=tuple(sorted(result.outcomes.items())),
        admitted=result.admitted,
        success=result.success,
        collisions=Status.COLLIDED in result.outcomes.values(),
        deadlock=result.deadlock,
        timeout=Status.TIMEOUT in result.outcomes.values(),
        last_arrival_time=last_arrival,
        normalized_time=ratio,
        trajectory_sha256=result.trajectory_sha256(),
    )


def select_admitted_scenarios(
    n_agents: int,
    count: int,
    *,
    split: str = "rollout_eval",
    allow_heldout_n10: bool = False,
    start_index: int = 0,
    index_step: int = 1,
) -> tuple[AdmittedScenario, ...]:
    """Select the first `count` expert-admitted scenarios along a split's indices."""
    seeds = _allowed_seeds(split, allow_heldout_n10)
    if split == "heldout_n10" and n_agents != 10:
        raise ValueError("heldout_n10 requires N=10")
    if count < 1 or index_step < 1:
        raise ValueError("count and index_step must be positive")
    if not isinstance(start_index, Integral) or not 0 <= start_index < len(seeds):
        raise ValueError(f"{split} start_index must be in [0, {len(seeds)})")

    dt = load_vehicle_params().dt
    selected = []
    for seed in seeds[start_index::index_step]:
        scenario = sample_scenario(seed, n_agents)
        result = run_episode(scenario, policy_fn=None)
        if result.admitted:
            selected.append(AdmittedScenario(scenario, _episode_metrics(result, dt)))
            if len(selected) == count:
                return tuple(selected)
    raise RuntimeError(f"{split}: found {len(selected)} of {count} requested admitted scenarios for N={n_agents}")


def select_e1_baseline_scenarios() -> tuple[AdmittedScenario, ...]:
    """Return the preregistered E1 lot, grouped by N in ascending seed order."""
    return (
        select_admitted_scenarios(2, 50, start_index=0, index_step=2)
        + select_admitted_scenarios(5, 50, start_index=1, index_step=2)
    )


class _ModelPolicy:
    def __init__(self, model: PolicyNet, norm: Normalization) -> None:
        self.model = model.cpu().eval()
        self.dtype = next(model.parameters()).dtype
        self.norm = norm

    @torch.no_grad()
    def __call__(
        self, _state: VehicleState, obs56: NDArray[np.float64], _context: PolicyContext,
    ) -> tuple[float, float]:
        obs = torch.tensor(obs56, dtype=self.dtype, device="cpu")
        actions = self.model(normalize_obs(obs, self.norm))
        v_cmd, delta_cmd = denormalize_actions(actions, self.norm).tolist()
        return v_cmd, delta_cmd


def _evaluate_episode(admitted: AdmittedScenario, policy_fn: PolicyFn, dt: float) -> EpisodeMetrics:
    # SIM-1 records policy-side admission failures and continues the episode.
    result = run_episode(admitted.scenario, policy_fn=policy_fn)
    return _episode_metrics(result, dt, admitted.expert)


_worker_policy: PolicyFn
_worker_dt: float


def _init_worker(policy_bytes: bytes, dt: float) -> None:
    global _worker_policy, _worker_dt
    torch.set_num_threads(1)
    _worker_policy, _worker_dt = pickle.loads(policy_bytes), dt


def _evaluate_in_worker(admitted: AdmittedScenario) -> EpisodeMetrics:
    return _evaluate_episode(admitted, _worker_policy, _worker_dt)


def _aggregate(episodes: Sequence[EpisodeMetrics]) -> AggregateMetrics:
    count = len(episodes)
    arrivals = [ep.last_arrival_time for ep in episodes if ep.last_arrival_time is not None]
    ratios = [ep.normalized_time for ep in episodes if ep.normalized_time is not None]
    return AggregateMetrics(
        n_episodes=count,
        success=sum(ep.success for ep in episodes) / count,
        collisions=sum(ep.collisions for ep in episodes) / count,
        deadlock=sum(ep.deadlock for ep in episodes) / count,
        timeout=sum(ep.timeout for ep in episodes) / count,
        last_arrival_time=fmean(arrivals) if arrivals else None,
        normalized_time=fmean(ratios) if ratios else None,
        n_paired_success=len(ratios),
    )


def evaluate_policy(
    scenarios: Sequence[AdmittedScenario],
    policy: PolicyNet | str | Path | PolicyFn | None,
    *,
    norm: Normalization | None = None,
    workers: int = 1,
    split: str = "rollout_eval",
    allow_heldout_n10: bool = False,
) -> RolloutReport:
    """Evaluate on the supplied scenarios in order, or summarize cached expert runs with None.

    Pass `norm` for an in-memory PolicyNet. Checkpoints supply their own norm.
    Process workers require a picklable, deterministic policy without cross-episode state.
    """
    seeds = _allowed_seeds(split, allow_heldout_n10)
    scenarios = tuple(scenarios)
    for admitted in scenarios:
        scenario = admitted.scenario
        seed, n_agents = scenario.episode_seed, len(scenario.agents)
        if not isinstance(seed, Integral) or seed not in seeds:
            raise ValueError(f"seed {seed!r} is outside {split}")
        if split == "heldout_n10" and n_agents != 10:
            raise ValueError("heldout_n10 requires N=10")
        if not admitted.expert.admitted or (admitted.expert.n_agents, admitted.expert.seed) != (n_agents, seed):
            raise ValueError(f"seed {seed}: expected a matching admitted expert reference")
    if not scenarios or workers < 1:
        raise ValueError("evaluation requires at least one admitted scenario and one worker")

    if isinstance(policy, PolicyNet):
        if norm is None:
            raise ValueError("an in-memory PolicyNet requires norm")
        policy = _ModelPolicy(deepcopy(policy), norm)
    elif isinstance(policy, (str, Path)):
        checkpoint = torch.load(policy, map_location="cpu", weights_only=True)
        with torch.device("meta"):
            model = PolicyNet()
        model.load_state_dict(checkpoint["model_state_dict"], assign=True)
        policy = _ModelPolicy(model, checkpoint["norm"])

    if policy is None:
        episodes = tuple(admitted.expert for admitted in scenarios)
    else:
        dt = load_vehicle_params().dt
        if workers == 1:
            threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                episodes = tuple(_evaluate_episode(admitted, policy, dt) for admitted in scenarios)
            finally:
                torch.set_num_threads(threads)
        else:
            # Serialize once so spawn does not invoke Torch's shared-memory tensor reducers.
            policy_bytes = pickle.dumps(policy)
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("spawn"),
                initializer=_init_worker, initargs=(policy_bytes, dt),
            ) as pool:
                episodes = tuple(pool.map(_evaluate_in_worker, scenarios))

    groups = defaultdict(list)
    for episode in episodes:
        groups[episode.n_agents].append(episode)
    return RolloutReport(episodes, _aggregate(episodes), {n: _aggregate(groups[n]) for n in sorted(groups)})
