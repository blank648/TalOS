"""Geometric queue-head eligibility and clockwise ranking for WORLD-1."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .arbiter import AgentId
from .world import OUTWARD, Pose, World


@dataclass(frozen=True, slots=True)
class LaneAgent:
    agent: AgentId
    arm: str
    pose: Pose


class GeometricPriority:
    def __init__(self, world: World) -> None:
        self.world = world

    def heads_in_approach(self, agents: Iterable[LaneAgent]) -> tuple[LaneAgent, ...]:
        """Find the physical queue heads and return eligible heads in rank order."""
        heads: dict[str, tuple[float, LaneAgent | None]] = {}
        for agent in agents:
            x, y, _ = agent.pose
            dx, dy = OUTWARD[agent.arm]
            along = x * dx + y * dy
            lateral = -x * dy + y * dx
            on_arm = self.world.b <= along <= self.world.b + self.world.A
            if not on_arm or not 0 < lateral <= self.world.w:
                continue
            current = heads.get(agent.arm)
            if current is None or along < current[0]:
                heads[agent.arm] = (along, agent)
            elif along == current[0]:
                # Equal progress gives no unique queue head on this arm.
                heads[agent.arm] = (along, None)

        eligible = []
        for _, head in heads.values():
            if head is not None:
                gap = self.world.front_to_stop_line(head.arm, head.pose)
                if 0 <= gap <= self.world.d_app + 1e-12:
                    eligible.append(head)
        return tuple(sorted(eligible, key=lambda agent: self.world.rank(agent.arm)))

    def select(
        self, agents: Iterable[LaneAgent], pending: Mapping[AgentId, str], zone: str = "Z1"
    ) -> AgentId | None:
        """Choose the highest-priority eligible head with a request for this zone."""
        for head in self.heads_in_approach(agents):
            if pending.get(head.agent) == zone:
                return head.agent
        return None
