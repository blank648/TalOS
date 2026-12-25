"""G2 checks for D3 scenario, geometry, admission and expert compatibility."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import talos_py

from sim2d.collector_d3 import DartNoise, run_expert
from sim2d.scenario import sample_scenario as sample_world1
from sim2d.scenarios_d3 import FLEET_SIZES, TOPOLOGIES, sample_scenario
from sim2d.sim import Status, run_episode
from sim2d.topo_adapter import TopologyObservation, TopologyScan, select_neighbors_k
from sim2d.topo_geometry import topology_world
from sim2d.topo_scenarios import sample_scenario as sample_ccr07
from sim2d.topo_sim import TopologySimulation, check_admission
from sim2d.vehicle import Command
from sim2d.world import World


@pytest.mark.parametrize("topology,n", list(product(TOPOLOGIES, FLEET_SIZES)))
def test_frozen_sampler_and_expert_paths(topology, n):
    seed = 126 + n
    scenario = sample_scenario(topology, seed, n)
    counts = {}
    for agent in scenario.agents:
        assert agent.start_gap == 0.10 + counts.get(agent.entry, 0) * 0.52
        assert 0.0 <= agent.start_delay < 3.0
        counts[agent.entry] = counts.get(agent.entry, 0) + 1
    extended = sample_scenario(topology, seed, 5)
    assert scenario == replace(extended, agents=extended.agents[:n])

    actual = run_expert(scenario)
    assert actual.primary_deadline_s == 30 + (15 if topology == "topo_5way" else 9) * n
    assert len(actual.initial_state_sha256) == 64
    if topology == "topo_4way":
        assert scenario == sample_world1(seed, n)
        baseline = run_episode(scenario)
        assert actual.admission_failure == baseline.admission_failure
        assert (actual.primary.physical_success, actual.primary.collision, actual.primary.deadlock,
                actual.primary.timeout, actual.primary.first_contact) == (
                    baseline.success, baseline.first_contact is not None, baseline.deadlock,
                    Status.TIMEOUT in baseline.outcomes.values(), baseline.first_contact,
                )
        world = World(scenario.quadrant)
        if baseline.success:
            assert actual.primary.finish_time == len(baseline.ticks) * 0.02
    else:
        if n in (2, 5):
            for parity_seed in (0, 37, seed, 90210):
                assert sample_scenario(topology, parity_seed, n) == sample_ccr07(topology, parity_seed, n)
        reference = TopologySimulation(scenario)
        baseline = reference.run(diagnose=topology == "topo_5way")
        assert actual.primary == baseline.primary
        assert actual.admission_failure == baseline.admission_failure
        assert actual.short_deadline == baseline.short_deadline
        assert reference.scan_period == 5 and reference.deadlock_ticks == 500
        world = reference.world
    assert world.b == (2.0 if topology == "topo_5way" else 1.4)
    assert world.vehicle.dt == 0.02
    assert actual.short_deadline_s == (30 + 9 * n if topology == "topo_5way" else None)

    rngs = {agent_id: np.random.default_rng([seed, agent_id, 0, 0xDA47]) for agent_id in range(n)}
    previous = {}
    windows = {}

    def check_dart_step(tick, agent_id, state, obs, target):
        if agent_id in previous:
            previous_tick, speed, steering = previous[agent_id]
            assert tick == previous_tick + 1
            assert state.u_prev.v == speed
            if steering is not None:
                assert state.u_prev.delta == steering
            assert -0.4614 <= state.u_prev.delta <= 0.4614
        window = tick // 10
        if agent_id not in windows or windows[agent_id][0] != window:
            windows[agent_id] = (window, 0.08 * rngs[agent_id].standard_normal())
        assert target.v == 0.0 or 0.02 <= target.v <= 0.50
        assert -0.4614 <= target.delta <= 0.4614
        noise = windows[agent_id][1] if target.v >= 0.02 else 0.0
        steering = None
        if abs(target.delta) < 0.4614 or target.delta * noise >= 0:
            steering = min(max(target.delta + noise, -0.4614), 0.4614)
        previous[agent_id] = (tick, target.v, steering)

    dart = run_expert(scenario, dart=True, capture_step=check_dart_step)
    assert previous
    assert dart.initial_state_sha256 == actual.initial_state_sha256
    assert dart.short_deadline_s == actual.short_deadline_s


def test_admission_checks_held_slots_and_composed_visibility():
    candidates = (0, 1, 2, 3)
    scan = TopologyScan(15, np.ones(360), np.ones(51), True, ())
    scans = {i: replace(scan, neighbor_ids=tuple(j for j in candidates if i != j)) for i in candidates}
    assert check_admission(19, candidates, scans) is None
    scans[1] = replace(scans[1], landmark_visible=False, neighbor_ids=(0, 2))
    assert check_admission(19, candidates, scans).missing_heads == (3,)
    assert not check_admission(19, candidates, scans).landmark_visible
    scans[1] = replace(scans[1], landmark_visible=True, neighbor_ids=(0, 2, 3))
    assert check_admission(19, (*candidates, 4), scans).missing_heads == (4,)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_inclusive_v2v_geometry_and_sentinel(topology):
    world = World("NE") if topology == "topo_4way" else topology_world(topology, "NE" if topology == "topo_3way" else 0)
    ego = talos_py.Agent(0, (0.0, 0.0, 0.0), 0.0)
    within = talos_py.Agent(1, (0.0, 6.0, 0.0), 0.0)
    outside = talos_py.Agent(2, (0.0, np.nextafter(6.0, np.inf), 0.0), 0.0)
    assert [agent.agent_id for agent in select_neighbors_k(ego, [within, outside], world)] == [1]
    obs = TopologyObservation(world)
    assert obs.use_sentinel is (topology == "topo_5way")
    assert obs.map_spec.b == world.b
    values, ids = obs.build(ego, [within, outside], (1.0, 0.0, 0.0), (0.0,) * 5,
                           np.full(360, 8.0), np.full(360, 8.0))
    assert values.shape == (56,) and ids == (1,)


def test_noise_draws_while_stopped_and_only_once_per_reached_window():
    noise = DartNoise(126, [0, 1])
    rng = np.random.default_rng([126, 0, 0, 0xDA47])
    eps0, eps1, eps2 = 0.08 * rng.standard_normal(3)
    assert noise.commands(3, 0, Command(0.019, 0.09)) == (Command(0.0, 0.09),) * 2
    assert noise.commands(9, 0, Command(0.02, 0.09)) == (Command(0.02, 0.09), Command(0.02, 0.09 + eps0))
    assert noise.commands(10, 0, Command(0.7, 0))[1] == Command(0.5, eps1)
    assert noise.commands(32, 0, Command(0.3, 0))[1] == Command(0.3, eps2)
    assert noise.commands(32, 0, Command(0.3, 1.0)) == (Command(0.3, 0.4614),) * 2
    independent = 0.08 * np.random.default_rng([126, 1, 0, 0xDA47]).standard_normal()
    assert noise.commands(32, 1, Command(0.3, 0))[1] == Command(0.3, independent)
