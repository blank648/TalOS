"""Deterministic CCR-07 seed streams, draw order, and queue placement."""

from dataclasses import dataclass
from numpy.random import default_rng
import yaml

from .params import CONFIG_DIR
from .topo_geometry import ARMS, VARIANTS, Arm, TopologyWorld, Variant
from .world import Pose

CCR07_BASES = yaml.safe_load((CONFIG_DIR / "topologies.yaml").read_text(encoding="utf-8"))["seed_bases"]
SPLIT_SIZE = 1_000_000
CANDIDATES_PER_CELL = 250_000
MAX_ATTEMPTS = 128
HEAD_GAP = 0.10
QUEUE_SPACING = 0.52


@dataclass(frozen=True, slots=True)
class TopologyAgent:
    agent_id: int
    entry: Arm
    exit: Arm
    start_gap: float
    start_delay: float

    def start_pose(self, world: TopologyWorld) -> Pose:
        x, y, theta = world.stop_pose(self.entry)
        nx, ny = world.normals[self.entry]
        return Pose(x + nx * self.start_gap, y + ny * self.start_gap, theta)


@dataclass(frozen=True, slots=True)
class TopologyScenario:
    topology: str
    episode_seed: int
    agents: tuple[TopologyAgent, ...]
    sigma_drift: float
    variant: Variant


def candidate_seed(topology: str, n_agents: int, index: int, *, independent: bool) -> int:
    if n_agents not in (2, 5) or not 0 <= index < CANDIDATES_PER_CELL:
        raise ValueError("CCR-07 requires fleet size 2 or 5 and a candidate index in [0, 250000)")
    return CCR07_BASES[topology] + (SPLIT_SIZE // 2 if independent else 0) + 2 * index + int(n_agents == 5)


def sample_scenario(topology: str, episode_seed: int, n_agents: int) -> TopologyScenario:
    if n_agents not in (2, 5):
        raise ValueError("CCR-07 requires fleet size 2 or 5")
    rng = default_rng(episode_seed)
    arms, variants = ARMS[topology], VARIANTS[topology]
    variant = variants[rng.integers(len(variants))]
    sigma_drift = float(rng.uniform(0.0, 0.15))
    queues = dict.fromkeys(arms, 0)
    agents = []
    for agent_id in range(n_agents):
        entry = arms[rng.integers(len(arms))]
        exits = tuple(arm for arm in arms if arm != entry)
        exit = exits[rng.integers(len(exits))]
        delay = float(rng.uniform(0.0, 3.0))
        gap = HEAD_GAP + queues[entry] * QUEUE_SPACING
        agents.append(TopologyAgent(agent_id, entry, exit, gap, delay))
        queues[entry] += 1
    return TopologyScenario(topology, episode_seed, tuple(agents), sigma_drift, variant)
