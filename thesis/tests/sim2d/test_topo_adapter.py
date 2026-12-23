"""OBS-1 adapter parity, filter boundaries, and sample-and-hold tests."""

from itertools import permutations
from math import atan2, cos, inf, nextafter, pi, sin, sqrt

import numpy as np
from numpy.random import SeedSequence, default_rng
import talos_py

from sim2d.topo_adapter import TopologyObservation, genuine_map_spec, select_neighbors_k
from sim2d.topo_geometry import topology_world
from sim2d.topo_scenarios import sample_scenario
from sim2d.topo_sim import TopologySimulation
from sim2d.world import OUTWARD, World


def _agent(agent_id, x, y, theta=0.0, speed=0.0):
    return talos_py.Agent(agent_id, (x - 0.09 * cos(theta), y - 0.09 * sin(theta), theta), speed)


def _ids(agents):
    return tuple(agent.agent_id for agent in agents)


def test_three_and_four_way_native_neighbor_and_observation_parity():
    rng = default_rng(128)
    for world in (topology_world("topo_3way", "NE"), World("NE")):
        adapter = TopologyObservation(world)
        assert adapter.builder_map.b == world.b
        for _ in range(40):
            traffic = []
            for arm in world.arms:
                nx, ny = OUTWARD[arm]
                for i, (long, side, direction) in enumerate(((0.2, 0.25, -1), (0.8, 0.25, -1),
                                                              (1.1, -0.25, 1), (1.7, -0.25, 1))):
                    along = world.b + long + rng.uniform(-0.02, 0.02)
                    traffic.append(_agent(len(traffic), along * nx - side * ny, along * ny + side * nx,
                                          atan2(direction * ny, direction * nx), 0.1 * (i + 1)))
            traffic.extend((_agent(len(traffic), -0.5, 0.4, pi / 3), _agent(len(traffic) + 1, 0.6, -0.7)))
            rng.shuffle(traffic)
            phys, virt = rng.uniform(world.r_min, world.r_max, size=(2, 360))
            proprio = tuple(rng.uniform(size=5))
            goal = (3.5, 0.1, 0.3)
            for ego in traffic:
                native = talos_py.select_neighbors(ego, traffic, adapter.map_spec)
                reference = talos_py.build_obs56(ego, traffic, adapter.map_spec, goal, proprio, phys, virt, world.r_max)
                values, ids = adapter.build(ego, traffic, goal, proprio, phys, virt)
                assert ids == _ids(native)
                np.testing.assert_array_equal(values, reference.values)
        for side in np.linspace(0.13, 0.37, 32):
            ego = _agent(0, -3.0, -side)
            for distance in (nextafter(6.0, 0.0), 6.0, nextafter(6.0, inf)):
                along = sqrt(distance**2 - (0.25 + side)**2) - 3.0
                other = _agent(1, along, 0.25, pi)
                ids = _ids(select_neighbors_k(ego, (other,), world))
                assert ids == _ids(talos_py.select_neighbors(ego, [other], adapter.map_spec))


def test_five_way_sentinel_preserves_order_for_adversarial_plaza_states():
    world = topology_world("topo_5way", 0)
    adapter = TopologyObservation(world)
    assert (adapter.builder_map.b, adapter.builder_map.w, adapter.builder_map.chassis_offset,
            adapter.builder_map.length, adapter.builder_map.width) == (1e6, 0.50, 0.090, 0.259, 0.223)
    ego = _agent(0, 0, 0)
    # The north-facing vehicle is in the pentagon but looks exited to a cardinal selector.
    false_exit = _agent(9, -0.35, 2.19, pi / 2)
    others = (false_exit, _agent(4, 1, 0.5), _agent(1, -1, 0.5), _agent(8, -2, 0.8))
    assert false_exit.agent_id not in _ids(talos_py.select_neighbors(ego, others, adapter.map_spec))
    scan = np.full(360, 6.0)
    for order in permutations(others):
        values, ids = adapter.build(ego, order, (4, 0, 0), (0,) * 5, scan, scan)
        assert ids == (1, 4, 8)
    for order in permutations(others[:3]):
        _, ids = adapter.build(ego, order, (4, 0, 0), (0,) * 5, scan, scan)
        assert ids == (1, 4, 9)
        assert ids == _ids(talos_py.select_neighbors(ego, select_neighbors_k(ego, order, world), adapter.builder_map))


def test_six_meter_lateral_and_full_exit_boundaries_and_ties():
    world = topology_world("topo_5way", 0)
    ego = _agent(0, 0, 0, pi / 2)
    boundary = _agent(1, 6, 0, pi / 2)
    beyond = _agent(2, nextafter(6.0, inf), 0, pi / 2)
    assert _ids(select_neighbors_k(ego, (beyond, boundary), world)) == (1,)

    ego_in = _agent(0, 4.0, 0.25, pi)
    tied_head_high = _agent(7, 2.4, 0.25, pi)
    tied_head_low = _agent(2, 2.4, 0.25, pi)
    tied_leader_high = _agent(9, 3.0, 0.50, pi)
    tied_leader_low = _agent(8, 3.0, 0.50, pi)
    just_outside = _agent(3, 3.2, nextafter(0.50, inf), pi)
    cars = (tied_head_high, tied_leader_high, tied_leader_low, tied_head_low, just_outside)
    assert _ids(select_neighbors_k(ego_in, cars, world)) == (3, 9, 2)
    # Ego must count as the inbound head, so a farther car alone is filtered.
    assert not select_neighbors_k(tied_head_low, (tied_leader_high,), world)
    # Use a zero-sine heading for an exactly zero chassis lateral coordinate.
    west_head, west_follower = _agent(1, -2.0, 0.0), _agent(2, -2.8, 0.0)
    assert _ids(select_neighbors_k(ego, (west_head, west_follower), World("NE"))) == (1,)
    # An out-of-range physical head still suppresses an in-range non-head on a different arm.
    far_head, near_follower = _agent(3, 2.2, 0.25, pi), _agent(4, 3.8, 0.25, pi)
    assert not select_neighbors_k(_agent(0, 9.0, 0.0), (near_follower, far_head), world)

    touching = _agent(7, world.b + 0.259 / 2, -0.25)
    clear = _agent(3, world.b + 0.259 / 2 + 2e-12, -0.25)
    assert _ids(select_neighbors_k(ego, (touching, clear), world)) == (7,)
    out_ego = _agent(0, 2.05, -0.25)
    out_other = _agent(2, world.b + 0.259 / 2 + 2e-12, -0.25)
    assert _ids(select_neighbors_k(out_ego, (clear, out_other), world)) == (2,)


def test_full_virtual_scan_noise_rate_and_sample_hold():
    scenario = sample_scenario("topo_5way", 8, 5)
    sim = TopologySimulation(scenario)
    world = sim.world
    traffic = list(sim.agents.values())
    assert sim.scan_period == 5
    initial = sim._observe(traffic, traffic)
    scan_rng = default_rng(SeedSequence(scenario.episode_seed).spawn(6)[0])
    boxes = sim._footprints(traffic)
    for agent in traffic:
        key = agent.agent_id
        origin = world.laser_pose(agent.pose)
        phys = talos_py.raycast(origin, world.static_segments, [], world.r_min, world.r_max)
        virt = talos_py.raycast(origin, [], [v for i, v in boxes.items() if i != key], world.r_min, world.r_max)
        noise = scan_rng.normal(0, sim.adapter.sigma_r, 360)
        np.testing.assert_array_equal(sim.scans[key].clean, np.minimum(phys, virt))
        np.testing.assert_array_equal(initial[key][8:44], talos_py.decimate36(
            np.minimum(np.clip(phys + noise, world.r_min, world.r_max),
                       np.clip(virt + noise, world.r_min, world.r_max)), world.r_max))
        assert len(sim.scans[key].neighbor_ids) < len(traffic) - 1
    for tick in range(1, 5):
        sim.tick = tick
        traffic[0].vehicle.step(0.3, 0.05)
        held = sim._observe(traffic, traffic)
        assert held[0][3:5].tolist() == [0.3, 0.05]
        for agent_id, values in held.items():
            assert sim.scans[agent_id].tick == 0
            np.testing.assert_array_equal(values[5:], initial[agent_id][5:])
            assert not np.array_equal(values[:3], initial[agent_id][:3])
    sim.tick = 5
    refreshed = sim._observe(traffic, traffic)
    assert sim.scans[0].tick == 5
    assert not np.array_equal(refreshed[0][8:44], initial[0][8:44])
