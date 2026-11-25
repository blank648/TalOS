"""Deterministic SIM-1 scenarios and split seed ranges."""

from dataclasses import dataclass
from functools import cache
from itertools import pairwise

from numpy.random import default_rng
import yaml

from .params import CONFIG_DIR
from .world import ARMS, FIRST_CLOCKWISE, OUTWARD, Pose, World


_SPLIT_SIZE = 1_000_000
_QUEUE_SPACING = 0.52
_HEAD_GAP = 0.10


@dataclass(frozen=True, slots=True)
class AgentScenario:
    agent_id: int
    entry: str
    maneuver: str
    start_gap: float  # Longitudinal distance from front bumper to stop line.
    start_delay: float = 0.0

    def start_pose(self, world: World) -> Pose:
        x, y, theta = world.stop_pose(self.entry)
        dx, dy = OUTWARD[self.entry]
        return Pose(x + dx * self.start_gap, y + dy * self.start_gap, theta)


@dataclass(frozen=True, slots=True)
class Scenario:
    episode_seed: int
    agents: tuple[AgentScenario, ...]
    sigma_drift: float
    quadrant: str


@cache
def _settings() -> dict:
    return yaml.safe_load((CONFIG_DIR / "sim.yaml").read_text(encoding="utf-8"))


def seed_ranges() -> dict[str, range]:
    """Return the configured split ranges and verify that they are disjoint."""
    ranges = {
        split: range(base, base + _SPLIT_SIZE)
        for split, base in _settings()["seed_bases"].items()
    }
    for earlier, later in pairwise(sorted(ranges.values(), key=lambda seeds: seeds.start)):
        if earlier.stop > later.start:
            raise ValueError("sim.yaml seed ranges overlap")
    return ranges


def seed_for_split(split: str, index: int) -> int:
    """Map a zero-based split index to an episode seed."""
    seeds = seed_ranges()[split]
    if not 0 <= index < len(seeds):
        raise ValueError(f"{split} seed index must be in [0, {len(seeds)})")
    return seeds[index]


def sample_scenario(episode_seed: int, n_agents: int) -> Scenario:
    """Sample an episode with the requested fleet size using only episode_seed."""
    if n_agents < 1:
        raise ValueError("n_agents must be positive")

    rng = default_rng(episode_seed)
    quadrant = str(rng.choice(tuple(FIRST_CLOCKWISE)))
    sigma_drift = float(rng.uniform(0.0, _settings()["sigma_max"]))
    queue_sizes = dict.fromkeys(ARMS, 0)
    agents = []
    for agent_id in range(n_agents):
        entry = str(rng.choice(ARMS))
        maneuver = str(rng.choice(("S", "L", "R"), p=(0.5, 0.25, 0.25)))
        gap = _HEAD_GAP + queue_sizes[entry] * _QUEUE_SPACING
        delay = float(rng.uniform(0.0, 3.0))
        agents.append(AgentScenario(agent_id, entry, maneuver, gap, delay))
        queue_sizes[entry] += 1

    return Scenario(episode_seed, tuple(agents), sigma_drift, quadrant)
