"""SIM-1 rollout acceptance and E1 pairing checks."""

from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from ml.eval import rollout
from ml.models.policy import OBS_TRANSFORM_VERSION, PolicyNet, denormalize_actions, normalize_obs
from ml.train_bc import train_bc
from sim2d.arbiter import NominalArbiter
from sim2d.expert import expert_command
from sim2d.scenario import seed_for_split
from sim2d.sim import AdmissionFailure, AgentStep, EpisodeResult, PolicyContext, Status, Tick, _Simulation
from sim2d.vehicle import Vehicle, VehicleState
from sim2d.world import World


@pytest.fixture(scope="module")
def admitted_scenarios():
    return (
        rollout.select_admitted_scenarios(2, 10, start_index=0, index_step=2)
        + rollout.select_admitted_scenarios(5, 10, start_index=1, index_step=2)
    )


def test_expert_policy_replays_twenty_episodes_exactly(admitted_scenarios):
    rng = np.random.default_rng(0)

    def replay_expert(state, _obs56, context):
        return expert_command(
            Vehicle(context.world.vehicle, state, rng=rng), context.route, context.world,
            lease=context.lease, arbiter=context.arbiter, leader=context.leader,
        )

    reference = rollout.evaluate_policy(admitted_scenarios, None)
    report = rollout.evaluate_policy(admitted_scenarios, replay_expert)
    assert report == reference  # Includes outcomes, arrival times and all trajectory hashes.
    assert report.overall.n_episodes == 20
    assert report.by_n[2].n_episodes == report.by_n[5].n_episodes == 10
    assert report.overall.n_paired_success > 0
    assert all(ep.last_arrival_time > 0 and ep.normalized_time == 1.0 for ep in report.episodes if ep.success)
    for ep in report.episodes:
        index = ep.seed - 9_000_000
        assert 0 <= index < 1_000_000
        assert index % 2 == (ep.n_agents == 5)


def _episode_result(scenario, *, status=Status.SUCCESS, tick=49, rejected=False):
    frame = Tick(tick, NominalArbiter().snapshot(), ())
    outcomes = {agent.agent_id: status for agent in scenario.agents}
    failure = AdmissionFailure(0, 0, False, ()) if rejected else None
    return EpisodeResult(scenario, (frame,), outcomes, failure)


def test_e1_baseline_uses_first_fifty_admitted_per_parity(monkeypatch):
    attempted = {2: [], 5: []}
    rejected = {2: {0, 4}, 5: {3, 5, 13}}

    def run_expert(scenario, policy_fn):
        assert policy_fn is None
        n = len(scenario.agents)
        index = scenario.episode_seed - 9_000_000
        attempted[n].append(index)
        return _episode_result(scenario, rejected=index in rejected[n])

    monkeypatch.setattr(rollout, "run_episode", run_expert)
    scenarios = rollout.select_e1_baseline_scenarios()
    assert len(scenarios) == 100
    for n, parity, group in ((2, 0, scenarios[:50]), (5, 1, scenarios[50:])):
        candidates = list(range(parity, parity + 2 * (50 + len(rejected[n])), 2))
        assert attempted[n] == candidates
        assert [(item.expert.n_agents, item.expert.seed) for item in group] == [
            (n, 9_000_000 + i) for i in candidates if i not in rejected[n]
        ]
        assert all(item.expert.admitted and item.expert.last_arrival_time == 1.0 for item in group)


def test_split_checks_run_before_any_simulation_or_checkpoint_load(monkeypatch):
    monkeypatch.setattr(rollout, "run_episode", lambda scenario, policy_fn: _episode_result(scenario))
    valid, = rollout.select_admitted_scenarios(2, 1)
    assert valid.scenario.episode_seed == 9_000_000

    def unexpected(*args, **kwargs):
        pytest.fail("split validation must precede simulation and checkpoint loading")

    monkeypatch.setattr(rollout, "run_episode", unexpected)
    monkeypatch.setattr(rollout.torch, "load", unexpected)
    for split in ("train", "val", "test", "unknown", "heldout_n10"):
        with pytest.raises(ValueError, match="split"):
            rollout.select_admitted_scenarios(10, 1, split=split)
        with pytest.raises(ValueError, match="split"):
            rollout.evaluate_policy((valid,), "checkpoint.pt", split=split)
    for split in ("train", "val", "test"):
        with pytest.raises(ValueError, match="split"):
            rollout.select_admitted_scenarios(10, 1, split=split, allow_heldout_n10=True)
        with pytest.raises(ValueError, match="split"):
            rollout.evaluate_policy((valid,), "checkpoint.pt", split=split, allow_heldout_n10=True)
    forbidden = [seed_for_split(split, 0) for split in ("train", "val", "test", "heldout_n10")]
    for seed in (*forbidden, 8_999_999, 10_000_000):
        invalid = replace(valid, scenario=replace(valid.scenario, episode_seed=seed))
        with pytest.raises(ValueError, match="outside rollout_eval"):
            rollout.evaluate_policy((valid, invalid), "checkpoint.pt", workers=2)
    for index in (-1, 1_000_000):
        with pytest.raises(ValueError, match="start_index"):
            rollout.select_admitted_scenarios(2, 1, start_index=index)


def test_heldout_n10_requires_explicit_opt_in_for_selection_and_evaluation(monkeypatch):
    monkeypatch.setattr(rollout, "run_episode", lambda scenario, policy_fn: _episode_result(scenario))
    heldout = dict(split="heldout_n10", allow_heldout_n10=True)
    scenarios = rollout.select_admitted_scenarios(10, 1, **heldout)
    with pytest.raises(ValueError, match="outside rollout_eval"):
        rollout.evaluate_policy(scenarios, None, allow_heldout_n10=True)
    with pytest.raises(ValueError, match="split"):
        rollout.evaluate_policy(scenarios, None, split="heldout_n10")
    with pytest.raises(ValueError, match="N=10"):
        rollout.select_admitted_scenarios(5, 1, **heldout)
    report = rollout.evaluate_policy(scenarios, lambda *_: (0.0, 0.0), **heldout)
    assert report.episodes[0].seed == 4_000_000
    assert report.by_n[10].n_episodes == 1


def test_metric_denominators_include_all_policy_outcomes(monkeypatch):
    def run_expert(scenario, policy_fn):
        assert policy_fn is None
        index = scenario.episode_seed - 9_000_000
        status = Status.TIMEOUT if index == 1 else Status.SUCCESS
        return _episode_result(scenario, status=status, tick=99 if index == 5 else 49)

    monkeypatch.setattr(rollout, "run_episode", run_expert)
    scenarios = (
        rollout.select_admitted_scenarios(2, 2, start_index=0, index_step=2)
        + rollout.select_admitted_scenarios(5, 3, start_index=1, index_step=2)
    )
    assert not scenarios[2].expert.success  # Admission is independent of the expert's outcome.

    def policy(*_):
        return 0.0, 0.0

    def run_policy(scenario, policy_fn):
        assert policy_fn is policy
        index = scenario.episode_seed - 9_000_000
        if index == 0:
            return _episode_result(scenario, tick=99, rejected=True)
        if index == 2:
            result = _episode_result(scenario, status=Status.DEADLOCK)
            return replace(result, outcomes=result.outcomes | {0: Status.COLLIDED})
        if index == 3:
            return _episode_result(scenario, status=Status.TIMEOUT)
        return _episode_result(scenario, tick=149)

    monkeypatch.setattr(rollout, "run_episode", run_policy)
    report = rollout.evaluate_policy(scenarios, policy)
    assert [ep.seed - 9_000_000 for ep in report.episodes] == [0, 2, 1, 3, 5]
    assert not report.episodes[0].admitted and report.episodes[0].success
    assert [ep.last_arrival_time for ep in report.episodes] == [2.0, None, 3.0, None, 3.0]
    assert [ep.normalized_time for ep in report.episodes] == [2.0, None, None, None, 1.5]
    assert report.overall == rollout.AggregateMetrics(5, 3 / 5, 1 / 5, 1 / 5, 1 / 5, 8 / 3, 1.75, 2)
    assert report.by_n[2] == rollout.AggregateMetrics(2, 0.5, 0.5, 0.5, 0.0, 2.0, 2.0, 1)
    assert report.by_n[5] == rollout.AggregateMetrics(3, 2 / 3, 0.0, 0.0, 1 / 3, 3.0, 1.5, 1)


@pytest.fixture
def norm():
    return dict(mean=[0.25] * 56, std=[0.5] * 56, v_max=0.50, delta_max=0.4614)


@pytest.mark.parametrize("mask", [(), (3,)])
def test_model_wrapper_uses_only_normalized_obs56_in_eval_mode(monkeypatch, norm, mask):
    obs = np.linspace(-1.0, 1.0, 56)
    obs.setflags(write=False)
    expected_input = normalize_obs(torch.tensor(obs, dtype=torch.float32), norm)
    if mask:
        assert expected_input[0] != 0 and expected_input[3] != 0
        expected_input[3] = 0
    output = torch.tensor([0.8, -0.3])

    class CheckedPolicy(PolicyNet):
        def forward(self, normalized):
            assert not self.training and not torch.is_grad_enabled()
            torch.testing.assert_close(normalized, expected_input, rtol=0, atol=0)
            return output

    monkeypatch.setattr(rollout, "run_episode", lambda scenario, policy_fn: _episode_result(scenario))
    scenarios = rollout.select_admitted_scenarios(2, 1)

    def run_model(scenario, policy_fn):
        assert policy_fn(object(), obs, object()) == tuple(denormalize_actions(output, norm).tolist())
        return _episode_result(scenario)

    monkeypatch.setattr(rollout, "run_episode", run_model)
    model = CheckedPolicy()
    threads = torch.get_num_threads()
    options = {"masked_obs_indices": mask} if mask else {}
    report = rollout.evaluate_policy(scenarios, model, norm=norm, **options)
    assert report.overall.normalized_time == 1.0
    assert model.training and torch.get_num_threads() == threads


def test_checkpoint_uses_saved_mask_and_c1_defaults_to_empty(monkeypatch, norm, tmp_path):
    model = PolicyNet()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.layers[0].weight[0, 0] = 1.0
        model.layers[0].weight[0, 3] = 1.0
        model.layers[2].weight[0, 0] = 1.0
        model.layers[4].weight[0, 0] = 1.0

    c1_path, masked_path = tmp_path / "c1.pt", tmp_path / "masked.pt"
    checkpoint = dict(model_state_dict=model.state_dict(), norm=norm, regime="Uniform", seed=0, update=1)
    torch.save(checkpoint, c1_path)
    torch.save(dict(checkpoint, masked_obs_indices=[3], obs_transform_version=OBS_TRANSFORM_VERSION), masked_path)

    monkeypatch.setattr(rollout, "run_episode", lambda scenario, policy_fn: _episode_result(scenario))
    scenarios = rollout.select_admitted_scenarios(2, 1)
    obs = np.full(56, 1.0)
    commands = []

    def run_model(scenario, policy_fn):
        commands.append(policy_fn(object(), obs, object()))
        return _episode_result(scenario)

    monkeypatch.setattr(rollout, "run_episode", run_model)
    rollout.evaluate_policy(scenarios, c1_path)
    rollout.evaluate_policy(scenarios, masked_path)
    rollout.evaluate_policy(scenarios, model, norm=norm, masked_obs_indices=(3,))

    with torch.no_grad():
        z = normalize_obs(torch.tensor(obs, dtype=torch.float32), norm)
        unmasked = tuple(denormalize_actions(model(z), norm).tolist())
        z[3] = 0.0
        masked = tuple(denormalize_actions(model(z), norm).tolist())
    assert commands == [unmasked, masked, masked]
    assert norm["v_max"] / 2 < masked[0] < unmasked[0]


def test_model_and_training_checkpoint_match_serial_and_parallel(admitted_scenarios, norm, tmp_path):
    train = tmp_path / "dataset" / "train"
    train.mkdir(parents=True)
    frames_per_episode = 512
    rows = [dict(ep_id=i, split="train", C=i / 3, n_frames=frames_per_episode) for i in range(3)]
    (train.parent / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (train.parent / "norm.json").write_text(json.dumps(norm))
    frames = frames_per_episode * len(rows)
    rng = np.random.default_rng(8)
    np.savez(
        train / "shard_000.npz",
        obs56=rng.normal(0.25, 0.5, (frames, 56)).astype(np.float32),
        act=rng.uniform([0.0, -norm["delta_max"]], [norm["v_max"], norm["delta_max"]], (frames, 2)).astype(np.float32),
        ep_id=np.repeat(np.arange(len(rows)), frames_per_episode),
    )
    output = tmp_path / "bc"
    summary = train_bc(train.parent, output, regime="Uniform", seed=3)
    checkpoint = output / summary["checkpoints"][-1]["path"]
    model = PolicyNet()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])

    scenarios = tuple(admitted_scenarios[i] for i in (10, 0, 11, 1))
    serial = rollout.evaluate_policy(scenarios, model, norm=norm, workers=1)
    assert [(ep.n_agents, ep.seed) for ep in serial.episodes] == [
        (len(item.scenario.agents), item.scenario.episode_seed) for item in scenarios
    ]
    assert serial == rollout.evaluate_policy(scenarios, model, norm=norm, workers=2)
    assert serial == rollout.evaluate_policy(scenarios, checkpoint, workers=1)
    assert serial == rollout.evaluate_policy(scenarios, str(checkpoint), workers=2)


def test_diagnostics_preserve_trajectory_observations_and_simulation_rng(admitted_scenarios, monkeypatch):
    scenarios = (admitted_scenarios[0], admitted_scenarios[10])
    captured = []
    running = False
    consults = 0
    policy_rng = np.random.default_rng(21)

    def replay_expert(state, _obs, context):
        return expert_command(
            Vehicle(context.world.vehicle, state, rng=policy_rng), context.route, context.world,
            lease=context.lease, arbiter=context.arbiter, leader=context.leader,
        )

    def run_and_capture(scenario, policy_fn):
        nonlocal running
        simulation = _Simulation(scenario, policy_fn)
        running = True
        result = simulation.run(stop_on_rejection=False)
        running = False
        captured.append((
            result.trajectory_sha256(),
            tuple(step.obs56.tobytes() for frame in result.ticks for step in frame.agents),
            simulation.scan_rng.bit_generator.state,
            tuple(agent.vehicle._rng.bit_generator.state for agent in simulation.agents.values()),
        ))
        return result

    def diagnostic_expert(vehicle, *args, **kwargs):
        nonlocal consults
        assert not running
        consults += 1
        vehicle._rng.random()
        return expert_command(vehicle, *args, **kwargs)

    monkeypatch.setattr(rollout, "run_episode", run_and_capture)
    monkeypatch.setattr(rollout, "expert_command", diagnostic_expert)
    plain = rollout.evaluate_policy(scenarios, replay_expert)
    assert plain.diagnostics is None and consults == 0
    diagnosed = rollout.evaluate_policy(scenarios, replay_expert, collect_diagnostics=True)
    assert diagnosed.episodes == plain.episodes
    assert diagnosed.by_n == plain.by_n and diagnosed.overall == plain.overall
    assert captured[:2] == captured[2:]
    assert consults > 0
    assert diagnosed.diagnostics.overall.first_restart.eligible > 0


def test_cached_expert_diagnostics_match_serial_and_parallel(admitted_scenarios):
    scenarios = (admitted_scenarios[10], admitted_scenarios[0])
    cached = rollout.evaluate_policy(scenarios, None)
    serial = rollout.evaluate_policy(scenarios, None, collect_diagnostics=True)
    assert serial.episodes == cached.episodes
    assert serial.by_n == cached.by_n
    assert serial == rollout.evaluate_policy(scenarios, None, collect_diagnostics=True, workers=2)


@pytest.mark.parametrize("stop_reason", ["Z1", "leader"])
@pytest.mark.parametrize("restarts", [True, False])
def test_diagnostics_measure_controlled_start_and_restart(monkeypatch, stop_reason, restarts):
    dt = 0.02
    scenario = rollout.sample_scenario(9_000_000, 3)
    start_delays = (0.04, 0.06, 2.0)
    scenario = replace(scenario, agents=tuple(
        replace(agent, start_gap=0.02, start_delay=delay)
        for agent, delay in zip(scenario.agents, start_delays)
    ))
    admitted = rollout.AdmittedScenario(scenario, rollout._episode_metrics(_episode_result(scenario), dt))
    world = World(scenario.quadrant)
    rng = np.random.default_rng(3)
    obs56, scan360 = np.zeros(56), np.zeros(360)
    waiting, granted = NominalArbiter(), NominalArbiter()
    granted.request(0, "Z1")
    lease = granted.try_grant(0)
    leader = VehicleState(*replace(scenario.agents[0], start_gap=-0.38).start_pose(world))

    def policy(_state, _obs, context):
        if context.agent_id == 0 and context.tick == 3:
            return 0.25, 0.0
        if context.agent_id == 0 and context.tick == 56 and restarts:
            return 0.6, 0.0
        return 0.019, 0.0

    def run_controlled(scenario, policy_fn):
        frames = []
        for tick in range(57):
            waiting.advance_to(tick)
            granted.advance_to(tick)
            has_lease = stop_reason == "leader" or tick >= 6
            snapshot = (granted if has_lease else waiting).snapshot()
            steps = []
            for spec in scenario.agents:
                state = VehicleState(*spec.start_pose(world), v_act={4: 0.04, 5: 0.01, 6: 0.005}.get(tick, 0.0))
                vehicle = Vehicle(world.vehicle, state, rng=rng)
                context = PolicyContext(
                    tick, spec.agent_id, world.routes[spec.entry, spec.maneuver], world,
                    lease if has_lease and spec.agent_id == 0 else None, snapshot,
                    leader if stop_reason == "leader" and spec.agent_id == 0 and tick == 5 else None,
                )
                command = policy_fn(state, obs56, context) if tick * dt >= spec.start_delay else (0.0, 0.0)
                vehicle.step(*command)
                steps.append(AgentStep(spec.agent_id, state, obs56, scan360, tick, vehicle.state, Status.ACTIVE))
            frames.append(Tick(tick, snapshot, tuple(steps)))
        return EpisodeResult(scenario, tuple(frames), {spec.agent_id: Status.TIMEOUT for spec in scenario.agents}, None)

    monkeypatch.setattr(rollout, "run_episode", run_controlled)
    diagnostics = rollout.evaluate_policy((admitted,), policy, collect_diagnostics=True).diagnostics
    first, blocked, delayed = diagnostics.episodes[0].agents
    assert first.first_start.opportunity_time == 0.04
    assert first.first_start.time_to_motion == 0.02
    assert first.first_start.window[0] == rollout.SpeedSample(2, 0.019, 0.0, 0.0)
    assert first.first_start.window[1] == rollout.SpeedSample(3, 0.25, 0.25, 0.0)
    assert blocked.first_start.time_to_motion is None and blocked.first_restart is None
    assert delayed.first_start is None and delayed.first_restart is None

    restart = first.first_restart
    assert restart.opportunity_time == 0.12
    assert restart.time_to_motion == (1.0 if restarts else None)
    assert restart.window[0] == rollout.SpeedSample(6, 0.019, 0.0, 0.005)
    assert [sample.tick for sample in restart.window] == list(range(6, 57))
    assert restart.window[-1] == rollout.SpeedSample(56, 0.6 if restarts else 0.019, 0.5 if restarts else 0.0, 0.0)
    assert diagnostics.overall == diagnostics.by_n[3] == rollout.StartRestartMetrics(
        rollout.MotionMetrics(2, 0.5, 1), rollout.MotionMetrics(1, float(restarts), int(not restarts)),
    )
