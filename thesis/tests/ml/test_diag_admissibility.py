"""The held scan includes immobilised robots and excludes robots that finished."""

from types import SimpleNamespace

import pytest

from experiments.e1_curriculum.diag_admissibility import geometry
from sim2d.sim import AdmissionFailure, Status
from sim2d.vehicle import VehicleState


def test_missing_head_geometry_uses_traffic_at_scan_time():
    def step(agent, x, y, status=Status.ACTIVE):
        state = VehicleState(x=x, y=y)
        return SimpleNamespace(agent_id=agent, state=state, next_state=state, status=status)

    traffic = [step(0, 0, 0), step(1, 2, 0), step(2, 0, 7)]
    old = SimpleNamespace(agents=[*traffic, step(3, 1, 0, Status.COLLIDED),
                                  step(4, 0, 2, Status.SUCCESS)])
    current = SimpleNamespace(agent_id=0, state=VehicleState(x=4, y=4), scan_tick=1)
    result = SimpleNamespace(scenario=SimpleNamespace(quadrant="NE"),
                             ticks=[old, SimpleNamespace(agents=traffic), SimpleNamespace(agents=[current])])
    failure = AdmissionFailure(2, 0, True, (1, 2))
    nearby, distant = geometry(result, failure, current)["missing_head_geometry"]
    assert nearby == dict(agent_id=1, distance_m=pytest.approx(2.0), outside_range=False, blocking_agent_ids=[3])
    assert distant == dict(agent_id=2, distance_m=pytest.approx(7.0), outside_range=True, blocking_agent_ids=[])
