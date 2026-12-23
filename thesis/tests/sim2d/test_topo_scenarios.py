"""Frozen streams, admission independence, and the primary E0-topo gate."""

import numpy as np
import pytest
import talos_py

from experiments.e2_topo import run_e0_topo
from sim2d.scenario import seed_ranges
from sim2d.topo_adapter import TopologyObservation
from sim2d.topo_geometry import ARMS, VARIANTS, topology_world
from sim2d.topo_scenarios import CCR07_BASES, MAX_ATTEMPTS, candidate_seed, sample_scenario
from sim2d.topo_sim import PhysicalOutcome, TopologyEpisode, TopologySimulation, check_admission
from sim2d.world import Pose


def test_replay_draw_order_disjoint_seeds_and_queue_geometry():
    assert CCR07_BASES == {"topo_3way": 11_000_000, "topo_5way": 12_000_000}
    intervals = [(r.start, r.stop) for r in seed_ranges().values()]
    for topology, base in CCR07_BASES.items():
        for independent in (False, True):
            starts = []
            ends = []
            for n in (2, 5):
                starts.append(candidate_seed(topology, n, 0, independent=independent))
                ends.append(candidate_seed(topology, n, 249_999, independent=independent))
                for index in (0, 1, 5, 99, 249_999):
                    seed = candidate_seed(topology, n, index, independent=independent)
                    assert seed == base + 500_000 * independent + 2 * index + (n == 5)
                    scenario = sample_scenario(topology, seed, n)
                    rng = np.random.default_rng(seed)
                    assert scenario.variant == rng.choice(VARIANTS[topology])
                    assert scenario.sigma_drift == rng.uniform(0, 0.15)
                    world = topology_world(topology, scenario.variant)
                    queued = dict.fromkeys(world.arms, 0)
                    for i, agent in enumerate(scenario.agents):
                        assert agent.agent_id == i
                        assert agent.entry == rng.choice(ARMS[topology])
                        assert agent.exit == rng.choice([arm for arm in ARMS[topology] if arm != agent.entry])
                        assert agent.start_delay == rng.uniform(0, 3)
                        assert agent.start_gap == 0.10 + queued[agent.entry] * 0.52
                        assert world.front_to_stop_line(agent.entry, agent.start_pose(world)) == pytest.approx(agent.start_gap)
                        queued[agent.entry] += 1
                    assert sample_scenario(topology, seed, n) == scenario
            assert starts[1] == starts[0] + 1 and ends[1] == ends[0] + 1
            intervals.append((starts[0], ends[1] + 1))
    intervals.sort()
    assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))


def test_clean_landmark_and_held_v2v_admission_independent_of_physical_success():
    world = topology_world("topo_5way", 0)
    sim = TopologySimulation(sample_scenario("topo_5way", 0, 5))
    traffic = list(sim.agents.values())
    sim._observe(traffic, traffic)
    scans = sim.scans
    failure = check_admission(3, (0, 1, 2, 3, 4), scans)
    assert failure.tick == 3 and failure.missing_heads
    assert scans[failure.agent_id].tick == 0
    successful = PhysicalOutcome(True, False, False, False, 50.0, None)
    timeout = PhysicalOutcome(False, False, False, True, None, None)
    assert not TopologyEpisode(successful, failure).admitted
    assert TopologyEpisode(timeout, None).admitted

    adapter = TopologyObservation(world)
    p = world.stop_pose(0)
    ego = talos_py.Agent(0, p, 0)
    rng = np.random.default_rng(1)
    scan = adapter.scan(0, p, ego, (), (), (0, 0, 0), (0,) * 5, rng)
    assert check_admission(4, (0,), {0: scan}) is None
    blocker = (1.75, 0.45, 0.0, 0.40, 0.50)
    occluded = adapter.scan(0, p, ego, (), (blocker,), (0, 0, 0), (0,) * 5, rng)
    assert not occluded.landmark_visible
    assert check_admission(4, (0,), {0: occluded}).missing_heads == ()


def test_gate_blocks_policy_rollout_on_primary_failure(monkeypatch, tmp_path):
    # Exercise a 5-way completion after the short diagnostic using a non-official seed.
    scenario = sample_scenario("topo_5way", 1, 5)
    result = TopologySimulation(scenario).run(diagnose=True)
    assert result.admitted and result.short_deadline.timeout
    assert result.primary.physical_success and 75 < result.primary.finish_time <= 105
    assert result.primary == TopologySimulation(scenario).run().primary
    assert result.continuation is None

    def make_cell(topology, n, rejected):
        short, long = 30 + 9 * n, 30 + 15 * n
        five_way = topology == "topo_5way"
        primary, diagnostic = (long, short) if five_way else (short, long)
        attempts, episodes, snapshots = [], [], []
        timely = dict(physical_success=True, timeout=False, collision=False, deadlock=False,
                      first_contact=None, finish_time=30)
        timed_out = dict(timely, physical_success=False, timeout=True, finish_time=None)
        for i in range(200 + rejected):
            seed = candidate_seed(topology, n, i, independent=True)
            if i < 2 * rejected and i % 2 == 0:
                attempts.append(dict(seed=seed, admitted=False, rejection_reason="missing V2V head"))
                continue
            attempts.append(dict(seed=seed, admitted=True))
            outcome = dict(timely, finish_time=short + 1) if five_way else timely
            episodes.append(dict(topology=topology, n_agents=n, seed=seed, **outcome))
            if five_way:
                snapshots.append(dict(seed=seed, deadline_s=diagnostic, **timed_out))
        field = "short_deadline_diagnostics" if five_way else "timeout_diagnostics"
        return dict(topology=topology, n_agents=n, primary_deadline_s=primary, diagnostic_deadline_s=diagnostic,
                    max_attempts=MAX_ATTEMPTS, attempts=attempts, episodes=episodes, n_admitted=200,
                    n_rejected=rejected, physical_success=1.0, timeout=0.0, collisions=0, deadlock=0,
                    rejection_rate=rejected / len(attempts), max_finish_time_s=episodes[-1]["finish_time"],
                    **{field: snapshots})

    summary = {"max_attempts": MAX_ATTEMPTS, "cells": [
        make_cell(topology, n, 133 if (topology, n) == ("topo_5way", 5) else 50)
        for topology, n in run_e0_topo.CELLS
    ]}
    run_e0_topo.require_primary_gate(summary)
    for i, (topology, n) in enumerate(run_e0_topo.CELLS):
        cells = summary["cells"].copy()
        cells[i] = make_cell(topology, n, cells[i]["n_rejected"] + 1)
        with pytest.raises(run_e0_topo.PrimaryGateFailure):
            run_e0_topo.require_primary_gate(dict(summary, cells=cells))
    cell = summary["cells"][-1]
    for row in cell["episodes"][-5:]:
        row.update(physical_success=False, timeout=True, finish_time=None)
    cell.update(physical_success=0.975, timeout=0.025)
    with pytest.raises(run_e0_topo.PrimaryGateFailure, match="Policy rollout is blocked"):
        run_e0_topo.require_primary_gate(summary)

    def collect(independent, workers):
        assert independent, "The benchmark must not be generated after a failed gate"
        return summary["cells"]

    monkeypatch.setattr(run_e0_topo, "_preflight", lambda: {"execution_commit": "test"})
    monkeypatch.setattr(run_e0_topo, "_collect_cells", collect)
    monkeypatch.setattr(run_e0_topo, "_print_cell", lambda cell: None)
    monkeypatch.setattr(run_e0_topo, "OUTPUT", tmp_path / "official")
    with pytest.raises(run_e0_topo.PrimaryGateFailure):
        run_e0_topo.run_official(workers=1)
    assert not run_e0_topo.OUTPUT.exists()
