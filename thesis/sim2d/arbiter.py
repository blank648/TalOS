"""ARB-1 reservation state machine on an injected logical clock."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType


AgentId = int | str


class Phase(StrEnum):
    FREE = "FREE"
    RESERVED = "RESERVED"
    OCCUPIED = "OCCUPIED"


@dataclass(frozen=True, slots=True)
class Lease:
    agent: AgentId
    zone: str
    gen: int


@dataclass(frozen=True, slots=True)
class ExitAck:
    agent: AgentId
    zone: str
    gen: int


@dataclass(frozen=True, slots=True)
class ZoneSnapshot:
    phase: Phase = Phase.FREE
    gen: int = 0
    lease: Lease | None = None
    deadline: int | None = None
    exit_ack: ExitAck | None = None

    @property
    def holder(self) -> AgentId | None:
        return self.lease.agent if self.lease is not None else None


@dataclass(frozen=True, slots=True)
class ArbiterSnapshot:
    tick: int
    zones: Mapping[str, ZoneSnapshot]
    pending: Mapping[AgentId, str]


class NominalArbiter:
    """Track permissions. The caller reports physical crossings and exits."""

    def __init__(self, zones: Iterable[str] = ("Z1",)) -> None:
        self._tick = 0
        self._zones = {zone: ZoneSnapshot() for zone in zones}
        self._pending: dict[AgentId, str] = {}

    def request(self, agent: AgentId, zone: str) -> None:
        """Record the agent's pending zone request."""
        if zone not in self._zones:
            raise KeyError(zone)
        self._pending[agent] = zone

    def try_grant(self, agent: AgentId, ttl: int | None = None) -> Lease | None:
        if ttl is not None and ttl < 0:
            raise ValueError("ttl must be nonnegative")
        zone = self._pending.get(agent)
        if zone is None:
            return None
        state = self._zones[zone]
        if state.phase != Phase.FREE:
            return None

        lease = Lease(agent, zone, state.gen + 1)
        deadline = None if ttl is None else self._tick + ttl
        self._zones[zone] = ZoneSnapshot(Phase.RESERVED, lease.gen, lease, deadline)
        del self._pending[agent]
        return lease

    def advance_to(self, tick: int) -> None:
        if tick < self._tick:
            raise ValueError("tick must be monotonic")
        self._tick = tick
        for zone, state in self._zones.items():
            if (
                state.phase == Phase.RESERVED
                and state.deadline is not None
                and tick >= state.deadline
            ):
                self._zones[zone] = ZoneSnapshot(gen=state.gen)

    def try_cross(self, lease: Lease) -> bool:
        state = self._zones.get(lease.zone)
        if (
            state is None
            or state.phase != Phase.RESERVED
            or state.lease != lease
            or (state.deadline is not None and self._tick >= state.deadline)
        ):
            return False
        self._zones[lease.zone] = replace(state, phase=Phase.OCCUPIED)
        return True

    def observe_exit(self, lease: Lease) -> ExitAck | None:
        """Record the caller's observation of complete physical exit."""
        state = self._zones.get(lease.zone)
        if state is None or state.phase != Phase.OCCUPIED or state.lease != lease:
            return None
        ack = ExitAck(lease.agent, lease.zone, lease.gen)
        self._zones[lease.zone] = replace(state, exit_ack=ack)
        return ack

    def deliver(self, ack: ExitAck) -> bool:
        state = self._zones.get(ack.zone)
        if state is None or state.phase != Phase.OCCUPIED or state.exit_ack != ack:
            return False
        self._zones[ack.zone] = ZoneSnapshot(gen=state.gen)
        return True

    def snapshot(self) -> ArbiterSnapshot:
        return ArbiterSnapshot(
            self._tick,
            MappingProxyType(self._zones.copy()),
            MappingProxyType(self._pending.copy()),
        )
