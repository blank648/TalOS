"""Isolated D3 scenario sampling using the frozen topology draw order."""

from numpy.random import default_rng

from .scenario import Scenario, sample_scenario as sample_world1
from .topo_geometry import ARMS, VARIANTS
from .topo_scenarios import HEAD_GAP, QUEUE_SPACING, TopologyAgent, TopologyScenario


FLEET_SIZES = (1, 2, 3, 4, 5)
TOPOLOGIES = ("topo_3way", "topo_4way", "topo_5way")
INTERVAL_WIDTH = 1_000_000


def candidate_seed(base: int, n_agents: int, index: int) -> int:
    if n_agents not in FLEET_SIZES or not 0 <= index < INTERVAL_WIDTH // len(FLEET_SIZES):
        raise ValueError("D3 requires fleet size 1 through 5 and a candidate index in [0, 200000)")
    return base + len(FLEET_SIZES) * index + n_agents - 1


def sample_scenario(topology: str, episode_seed: int, n_agents: int) -> Scenario | TopologyScenario:
    """Draw a fresh D3 scenario without changing WORLD-1 or CCR-07 sampling."""
    if n_agents not in FLEET_SIZES:
        raise ValueError("D3 requires fleet size 1 through 5")
    if topology == "topo_4way":
        return sample_world1(episode_seed, n_agents)

    rng = default_rng(episode_seed)
    arms, variants = ARMS[topology], VARIANTS[topology]
    variant = variants[rng.integers(len(variants))]
    sigma_drift = float(rng.uniform(0.0, 0.15))
    queues = dict.fromkeys(arms, 0)
    agents = []
    for agent_id in range(n_agents):
        entry = arms[rng.integers(len(arms))]
        exits = tuple(arm for arm in arms if arm != entry)
        exit_arm = exits[rng.integers(len(exits))]
        delay = float(rng.uniform(0.0, 3.0))
        gap = HEAD_GAP + queues[entry] * QUEUE_SPACING
        agents.append(TopologyAgent(agent_id, entry, exit_arm, gap, delay))
        queues[entry] += 1
    return TopologyScenario(topology, episode_seed, tuple(agents), sigma_drift, variant)
