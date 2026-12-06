"""Closed-loop SIM-1 evaluation on a fixed, expert-admitted scenario set."""

from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from itertools import repeat
from math import isclose
from multiprocessing import get_context
from numbers import Integral
from pathlib import Path
import pickle
from statistics import fmean

import numpy as np
from numpy.random import Generator, default_rng
from numpy.typing import NDArray
import torch

from ml.models.policy import (
    Normalization,
    PolicyNet,
    denormalize_actions,
    normalize_masked_obs_indices,
    preprocess_obs,
)
from sim2d.expert import expert_command
from sim2d.params import load_vehicle_params
from sim2d.scenario import Scenario, sample_scenario, seed_ranges
from sim2d.sim import ContactKind, EpisodeResult, PolicyContext, PolicyFn, Status, run_episode
from sim2d.vehicle import Command, Vehicle, VehicleState


_RESTART_SPEED = 0.02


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
class FixedEpisodeMetrics:
    n_agents: int
    seed: int
    physical_success: bool
    admissibility_violation: bool
    deadlock: bool
    timeout: bool
    first_contact: ContactKind | None
    finish_time: float | None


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
class SpeedSample:
    """Raw command, applied speed and pre-actuation actual speed at a SIM-1 tick."""

    tick: int
    v_cmd: float
    v_app: float
    v_act: float


@dataclass(frozen=True, slots=True)
class MotionDiagnostic:
    """Measure from eligibility through the last available tick for this agent."""

    opportunity_time: float
    time_to_motion: float | None
    window: tuple[SpeedSample, ...]  # The first sample is the opportunity tick.


@dataclass(frozen=True, slots=True)
class AgentDiagnostics:
    agent_id: int
    first_start: MotionDiagnostic | None
    first_restart: MotionDiagnostic | None


@dataclass(frozen=True, slots=True)
class EpisodeDiagnostics:
    n_agents: int
    seed: int
    agents: tuple[AgentDiagnostics, ...]


@dataclass(frozen=True, slots=True)
class MotionMetrics:
    eligible: int
    fraction_within_1s: float | None
    blocked_at_end: int


@dataclass(frozen=True, slots=True)
class StartRestartMetrics:
    first_start: MotionMetrics
    first_restart: MotionMetrics


@dataclass(frozen=True, slots=True)
class RolloutDiagnostics:
    episodes: tuple[EpisodeDiagnostics, ...]
    overall: StartRestartMetrics
    by_n: dict[int, StartRestartMetrics]


@dataclass(frozen=True, slots=True)
class RolloutReport:
    episodes: tuple[EpisodeMetrics, ...]
    overall: AggregateMetrics
    by_n: dict[int, AggregateMetrics]
    diagnostics: RolloutDiagnostics | None = None


def _allowed_seeds(split: str, allow_heldout_n10: bool) -> range:
    if split != "rollout_eval" and not (split == "heldout_n10" and allow_heldout_n10):
        raise ValueError(f"split {split!r} is not enabled for rollout evaluation")
    return seed_ranges()[split]


def _finish_time(result: EpisodeResult, dt: float) -> float | None:
    # SIM-1 reports a crossing after integrating the zero-based arrival tick.
    return (result.ticks[-1].tick + 1) * dt if result.success else None


def _episode_metrics(result: EpisodeResult, dt: float, expert: EpisodeMetrics | None = None) -> EpisodeMetrics:
    last_arrival = _finish_time(result, dt)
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
    def __init__(self, model: PolicyNet, norm: Normalization, masked_obs_indices: Sequence[int] = ()) -> None:
        self.model = model.cpu().eval()
        self.dtype = next(model.parameters()).dtype
        self.norm = norm
        self.masked_obs_indices = normalize_masked_obs_indices(masked_obs_indices)

    @torch.no_grad()
    def __call__(
        self, _state: VehicleState, obs56: NDArray[np.float64], _context: PolicyContext,
    ) -> tuple[float, float]:
        obs = torch.tensor(obs56, dtype=self.dtype, device="cpu")
        actions = self.model(preprocess_obs(obs, self.norm, self.masked_obs_indices))
        v_cmd, delta_cmd = denormalize_actions(actions, self.norm).tolist()
        return v_cmd, delta_cmd


def _checkpoint_policy(path: str | Path) -> _ModelPolicy:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        model = PolicyNet()
    model.load_state_dict(checkpoint["model_state_dict"], assign=True)
    return _ModelPolicy(model, checkpoint["norm"], checkpoint.get("masked_obs_indices", ()))


@lru_cache(maxsize=1)
def _fixed_policy(checkpoint: Path, checkpoint_sha256: str) -> _ModelPolicy:
    # Key the worker's most recent model by path and content identity.
    return _checkpoint_policy(checkpoint)


def _evaluate_fixed_episode(
    scenario_id: tuple[int, int], checkpoint: Path | None, checkpoint_sha256: str | None,
) -> FixedEpisodeMetrics:
    n_agents, seed = scenario_id
    policy = None if checkpoint is None else _fixed_policy(checkpoint, checkpoint_sha256)
    result = run_episode(sample_scenario(seed, n_agents), policy_fn=policy)
    return FixedEpisodeMetrics(
        n_agents=len(result.scenario.agents), seed=result.scenario.episode_seed,
        physical_success=result.success, admissibility_violation=not result.admitted,
        deadlock=result.deadlock, timeout=Status.TIMEOUT in result.outcomes.values(),
        first_contact=result.first_contact, finish_time=_finish_time(result, load_vehicle_params().dt),
    )


def evaluate_fixed_lot(
    scenario_ids: Sequence[tuple[int, int]], checkpoint: Path | None, *,
    split: str, checkpoint_sha256: str | None, executor: Executor,
) -> tuple[FixedEpisodeMetrics, ...]:
    """Replay every supplied (N, seed) exactly once, in order, without admission filtering.

    Use a process executor with one Torch thread per worker. Pass no checkpoint
    for an expert replay. SIM-1 records admission violations and continues.
    """
    seeds = _allowed_seeds(split, allow_heldout_n10=True)
    if not scenario_ids:
        raise ValueError("Fixed-lot evaluation requires scenario IDs")
    if (checkpoint is None) != (checkpoint_sha256 is None):
        raise ValueError("A checkpoint and its digest must be supplied together")
    for n_agents, seed in scenario_ids:
        if not isinstance(seed, Integral) or seed not in seeds:
            raise ValueError(f"seed {seed!r} is outside {split}")
        if split == "heldout_n10" and n_agents != 10:
            raise ValueError("heldout_n10 requires N=10")
    return tuple(executor.map(_evaluate_fixed_episode, scenario_ids, repeat(checkpoint), repeat(checkpoint_sha256)))


def _expert_on_state(state: VehicleState, context: PolicyContext, rng: Generator) -> Command:
    # EXP-1 reads only state and params. The vehicle owns no simulator RNG or dynamics state.
    vehicle = Vehicle(context.world.vehicle, state, rng=rng)
    return expert_command(
        vehicle, context.route, context.world,
        lease=context.lease, arbiter=context.arbiter, leader=context.leader,
    )


def _motion_diagnostic(
    window: tuple[SpeedSample, ...], opportunity_time: float, dt: float,
) -> MotionDiagnostic:
    first_tick = window[0].tick
    offset = first_tick * dt - opportunity_time
    delay = next(((sample.tick - first_tick) * dt + offset for sample in window if sample.v_app > 0), None)
    return MotionDiagnostic(opportunity_time, delay, window)


def _agent_diagnostics(
    agent_id: int,
    start_delay: float,
    timeline: Sequence[tuple[SpeedSample, VehicleState, PolicyContext]],
    dt: float,
    rng: Generator,
) -> AgentDiagnostics:
    if not timeline:
        return AgentDiagnostics(agent_id, None, None)

    samples = tuple(sample for sample, _, _ in timeline)
    start = _motion_diagnostic(samples, start_delay, dt)
    started = False
    stopped_in_traffic = False
    for index, (sample, state, context) in enumerate(timeline):
        if not started:
            started = sample.v_app > 0
            continue

        v_eps = context.world.vehicle.v_eps
        stopped = sample.v_app == 0.0 and state.v_act < v_eps
        if stopped_in_traffic or stopped:
            v_expert, _ = _expert_on_state(state, context, rng)
            if stopped_in_traffic and v_expert >= _RESTART_SPEED:
                restart = _motion_diagnostic(samples[index:], sample.tick * dt, dt)
                return AgentDiagnostics(agent_id, start, restart)
            # At rest, EXP-1 only requests a sub-threshold speed for Z1 or a leader.
            if stopped and v_expert < v_eps:
                stopped_in_traffic = True
    return AgentDiagnostics(agent_id, start, None)


_EpisodeEvaluation = tuple[EpisodeMetrics, EpisodeDiagnostics | None]


def _evaluate_episode(
    admitted: AdmittedScenario, policy_fn: PolicyFn | None, dt: float, collect_diagnostics: bool,
) -> _EpisodeEvaluation:
    # SIM-1 records policy-side admission failures and continues the episode.
    if not collect_diagnostics:
        result = run_episode(admitted.scenario, policy_fn=policy_fn)
        return _episode_metrics(result, dt, admitted.expert), None

    commands: dict[tuple[int, int], tuple[float, PolicyContext]] = {}
    rng = default_rng(0)

    def record(state: VehicleState, obs56: NDArray[np.float64], context: PolicyContext) -> tuple[float, float]:
        command = (
            _expert_on_state(state, context, rng) if policy_fn is None else policy_fn(state, obs56, context)
        )
        commands[context.tick, context.agent_id] = (command[0], context)
        return command

    result = run_episode(admitted.scenario, policy_fn=record)
    episode = _episode_metrics(result, dt, admitted.expert)
    timelines = defaultdict(list)
    for frame in result.ticks:
        for step in frame.agents:
            recorded = commands.get((frame.tick, step.agent_id))
            if recorded is not None:
                v_cmd, context = recorded
                sample = SpeedSample(frame.tick, v_cmd, step.u_app.v, step.state.v_act)
                timelines[step.agent_id].append((sample, step.state, context))

    agents = tuple(
        _agent_diagnostics(agent.agent_id, agent.start_delay, timelines[agent.agent_id], dt, rng)
        for agent in sorted(result.scenario.agents, key=lambda agent: agent.agent_id)
    )
    return episode, EpisodeDiagnostics(episode.n_agents, episode.seed, agents)


_worker_policy: PolicyFn | None
_worker_dt: float
_worker_collect_diagnostics: bool


def _init_worker(policy_bytes: bytes, dt: float, collect_diagnostics: bool) -> None:
    global _worker_policy, _worker_dt, _worker_collect_diagnostics
    torch.set_num_threads(1)
    _worker_policy, _worker_dt = pickle.loads(policy_bytes), dt
    _worker_collect_diagnostics = collect_diagnostics


def _evaluate_in_worker(admitted: AdmittedScenario) -> _EpisodeEvaluation:
    return _evaluate_episode(admitted, _worker_policy, _worker_dt, _worker_collect_diagnostics)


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


def _motion_metrics(diagnostics: Sequence[MotionDiagnostic | None]) -> MotionMetrics:
    delays = [item.time_to_motion for item in diagnostics if item is not None]
    within_1s = sum(
        delay is not None and (delay <= 1.0 or isclose(delay, 1.0, rel_tol=0.0, abs_tol=1e-12))
        for delay in delays
    )
    return MotionMetrics(len(delays), within_1s / len(delays) if delays else None, delays.count(None))


def _aggregate_diagnostics(episodes: Sequence[EpisodeDiagnostics]) -> StartRestartMetrics:
    agents = [agent for episode in episodes for agent in episode.agents]
    return StartRestartMetrics(
        _motion_metrics([agent.first_start for agent in agents]),
        _motion_metrics([agent.first_restart for agent in agents]),
    )


def evaluate_policy(
    scenarios: Sequence[AdmittedScenario],
    policy: PolicyNet | str | Path | PolicyFn | None,
    *,
    norm: Normalization | None = None,
    masked_obs_indices: Sequence[int] = (),
    collect_diagnostics: bool = False,
    workers: int = 1,
    split: str = "rollout_eval",
    allow_heldout_n10: bool = False,
) -> RolloutReport:
    """Evaluate on the supplied scenarios in order, or summarize cached expert runs with None.

    Pass `norm` and the training mask for an in-memory PolicyNet. Checkpoints
    supply their own norm and mask. Diagnostics include per-agent speed windows
    and eligible-agent aggregates. With diagnostics, expert runs are replayed.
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
        policy = _ModelPolicy(deepcopy(policy), norm, masked_obs_indices)
    elif isinstance(policy, (str, Path)):
        policy = _checkpoint_policy(policy)

    diagnostics = None
    if policy is None and not collect_diagnostics:
        episodes = tuple(admitted.expert for admitted in scenarios)
    else:
        dt = load_vehicle_params().dt
        if workers == 1:
            threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                evaluated = tuple(
                    _evaluate_episode(admitted, policy, dt, collect_diagnostics) for admitted in scenarios
                )
            finally:
                torch.set_num_threads(threads)
        else:
            # Serialize once so spawn does not invoke Torch's shared-memory tensor reducers.
            policy_bytes = pickle.dumps(policy)
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("spawn"),
                initializer=_init_worker, initargs=(policy_bytes, dt, collect_diagnostics),
            ) as pool:
                evaluated = tuple(pool.map(_evaluate_in_worker, scenarios))
        episodes = tuple(episode for episode, _ in evaluated)
        if collect_diagnostics:
            recorded = tuple(item for _, item in evaluated if item is not None)
            grouped = defaultdict(list)
            for item in recorded:
                grouped[item.n_agents].append(item)
            diagnostics = RolloutDiagnostics(
                recorded, _aggregate_diagnostics(recorded),
                {n: _aggregate_diagnostics(grouped[n]) for n in sorted(grouped)},
            )

    groups = defaultdict(list)
    for episode in episodes:
        groups[episode.n_agents].append(episode)
    return RolloutReport(
        episodes, _aggregate(episodes), {n: _aggregate(groups[n]) for n in sorted(groups)}, diagnostics,
    )
