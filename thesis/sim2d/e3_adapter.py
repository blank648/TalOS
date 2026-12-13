"""Episode-local privileged inputs for the private E3 evaluator."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ml.dataset.generate import _neighbor_frames

from .scenario import Scenario
from .sim import EpisodeResult, PolicyContext, PolicyFn, _Simulation
from .vehicle import VehicleState
from .world import World


_E3Predictor = Callable[
    [NDArray[np.float32], NDArray[np.uint16], NDArray[np.float32]], tuple[float, float],
]


class _E3Adapter:
    def __init__(self, predict: _E3Predictor) -> None:
        self._predict = predict
        self._held: dict[int, tuple[NDArray[np.uint16], NDArray[np.float32]]] = {}

    def capture_scans(
        self, clean: dict[int, NDArray[np.float64]], traffic: dict[int, VehicleState],
        ranks: dict[int, int], world: World,
    ) -> None:
        """Capture pre-command DATA-1 geometry for each active agent at a scan tick."""
        neighbors = _neighbor_frames(traffic, list(clean), ranks, world)
        held = {}
        for agent_id, scan_m in clean.items():
            scan_mm = np.rint(scan_m * 1000).astype(np.uint16)
            scan_mm.setflags(write=False)
            neighbors[agent_id].setflags(write=False)
            held[agent_id] = scan_mm, neighbors[agent_id]
        self._held = held

    def policy(
        self, _state: VehicleState, obs56: NDArray[np.float64], context: PolicyContext,
    ) -> tuple[float, float]:
        scan_mm, neighbors = self._held[context.agent_id]
        return self._predict(obs56[:8].astype(np.float32), scan_mm, neighbors)


def _run_e3_episode(
    scenario: Scenario, predict: _E3Predictor, *, wrap_policy: Callable[[PolicyFn], PolicyFn] | None = None,
) -> EpisodeResult:
    """Run SIM-1 with a predictor that receives only ego/target, clean scan, and neighbors."""
    adapter = _E3Adapter(predict)
    policy = adapter.policy if wrap_policy is None else wrap_policy(adapter.policy)
    return _Simulation(scenario, policy, e3_adapter=adapter).run(stop_on_rejection=False)
