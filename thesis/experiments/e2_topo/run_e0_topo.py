"""Run the independent CCR-07 expert gate and freeze the official benchmark."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from sim2d.topo_geometry import topology_world
from sim2d.topo_scenarios import CANDIDATES_PER_CELL, CCR07_BASES, MAX_ATTEMPTS, candidate_seed, sample_scenario
from sim2d.topo_sim import TopologySimulation, diagnostic_deadline, primary_deadline
from tools.dod import _ccr07_ordered_lots, audit_ccr07_e0, check_ccr07_prereg, git

OUTPUT = Path(__file__).resolve().parents[2] / "results/e0_topo"
CELLS = tuple(product(CCR07_BASES, (2, 5)))


class PrimaryGateFailure(RuntimeError):
    """The primary E0-topo results preclude freezing an official benchmark."""


def _attempt(seed, result) -> dict:
    failure = result.admission_failure
    row = {"seed": seed, "admitted": result.admitted}
    if failure is not None:
        reasons = []
        if not failure.landmark_visible:
            reasons.append("no clean composed landmark ray")
        if failure.missing_heads:
            reasons.append("grant candidates missing from held V2V slots")
        row.update(rejection_reason=" and ".join(reasons), admission_failure=asdict(failure))
    return row


def _collect(topology: str, n_agents: int, independent: bool) -> dict:
    goal = 200 if independent else 50
    attempts, episodes, diagnostics, frozen_scenarios = [], [], [], []
    primary_s = primary_deadline(topology, n_agents)
    diagnostic_s = diagnostic_deadline(topology, n_agents)
    all_maneuvers, admitted_maneuvers = Counter(), Counter()
    since_admission = 0
    for index in range(CANDIDATES_PER_CELL):
        seed = candidate_seed(topology, n_agents, index, independent=independent)
        scenario = sample_scenario(topology, seed, n_agents)
        world = topology_world(topology, scenario.variant)
        maneuvers = [world.routes[agent.entry, agent.exit].maneuver for agent in scenario.agents]
        all_maneuvers.update(maneuvers)
        result = TopologySimulation(scenario).run(diagnose=independent, stop_on_rejection=True)
        attempts.append(_attempt(seed, result))
        since_admission += 1
        if not result.admitted:
            if since_admission == MAX_ATTEMPTS:
                raise PrimaryGateFailure(f"{topology} N={n_agents}: admission exhausted at seed {seed}")
            continue
        since_admission = 0
        admitted_maneuvers.update(maneuvers)
        episodes.append(dict(topology=topology, n_agents=n_agents, seed=seed, **asdict(result.primary)))
        diagnostic = result.short_deadline if diagnostic_s < primary_s else result.continuation
        if diagnostic is not None:
            diagnostics.append(dict(seed=seed, deadline_s=diagnostic_s, **asdict(diagnostic)))
        if not independent:
            frozen_scenarios.append(asdict(scenario))
        if len(episodes) == goal:
            break
    else:
        raise PrimaryGateFailure(f"{topology} N={n_agents}: candidate seed stream exhausted")

    physical_successes = sum(row["physical_success"] for row in episodes)
    timeouts = sum(row["timeout"] for row in episodes)
    finishes = [row["finish_time"] for row in episodes if row["physical_success"]]
    cell = dict(topology=topology, n_agents=n_agents, attempts=attempts, episodes=episodes,
                primary_deadline_s=primary_s, max_attempts=MAX_ATTEMPTS,
                n_admitted=len(episodes), n_rejected=len(attempts) - len(episodes),
                physical_success=physical_successes / len(episodes), collisions=sum(row["collision"] for row in episodes),
                timeout=timeouts / len(episodes), deadlock=sum(row["deadlock"] for row in episodes),
                rejection_rate=(len(attempts) - len(episodes)) / len(attempts), max_finish_time_s=max(finishes, default=None),
                maneuvers={"attempted": dict(all_maneuvers), "admitted": dict(admitted_maneuvers)})
    if independent:
        field = "short_deadline_diagnostics" if diagnostic_s < primary_s else "timeout_diagnostics"
        cell.update(diagnostic_deadline_s=diagnostic_s)
        cell[field] = diagnostics
    else:
        cell.update(scenario_ids=[row["seed"] for row in episodes], scenarios=frozen_scenarios)
    return cell


def require_primary_gate(summary: dict) -> None:
    """Require the protected primary-deadline audit before benchmark generation."""
    try:
        audit_ccr07_e0(summary)
    except (AssertionError, KeyError, TypeError, ValueError) as error:
        raise PrimaryGateFailure("E0-topo failed its primary gate. Policy rollout is blocked.") from error


def _print_cell(cell: dict) -> None:
    print(f"{cell['topology']} N={cell['n_agents']} at {cell['primary_deadline_s']} s: "
          f"{cell['physical_success']:.1%} physical success, {cell['collisions']} collisions, "
          f"{cell['deadlock']} deadlocks, {cell['timeout']:.1%} timeout, "
          f"{cell['n_rejected']}/{len(cell['attempts'])} rejected ({cell['rejection_rate']:.2%}), "
          f"max finish time {cell['max_finish_time_s']} s", flush=True)
    deadline = cell["diagnostic_deadline_s"]
    if "short_deadline_diagnostics" in cell:
        diagnostics = cell["short_deadline_diagnostics"]
        completed = sum(row["physical_success"] for row in diagnostics)
        timeouts = sum(row["timeout"] for row in diagnostics)
        print(f"  At {deadline} s: {completed}/{len(diagnostics)} physical successes, {timeouts} timeouts", flush=True)
    else:
        diagnostics = cell["timeout_diagnostics"]
        recovered = sum(row["physical_success"] for row in diagnostics)
        still_timed_out = sum(row["timeout"] for row in diagnostics)
        print(f"  At {deadline} s: {recovered}/{len(diagnostics)} primary timeouts recovered, "
              f"{still_timed_out} still timed out", flush=True)


def _collect_cells(independent: bool, workers: int) -> list[dict]:
    if workers == 1:
        return [_collect(*cell, independent) for cell in CELLS]
    with ProcessPoolExecutor(max_workers=min(workers, len(CELLS))) as executor:
        futures = [executor.submit(_collect, *cell, independent) for cell in CELLS]
        return [future.result() for future in futures]


def _json_bytes(data: dict) -> bytes:
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _preflight() -> dict:
    if git("branch", "--show-current").decode().strip() != "c3/ccr07-topo" or git("status", "--porcelain"):
        raise ValueError("An official run requires the clean c3/ccr07-topo branch")
    provenance, _ = check_ccr07_prereg(require_empty=True)
    return provenance


def run_official(workers: int) -> None:
    if workers < 1:
        raise ValueError("workers must be positive")
    provenance = _preflight()
    print(f"E0-topo execution commit {provenance['execution_commit']}", flush=True)
    summary = dict(provenance=provenance, max_attempts=MAX_ATTEMPTS, cells=_collect_cells(True, workers))
    for cell in summary["cells"]:
        _print_cell(cell)
    require_primary_gate(summary)
    print("E0-topo primary gate passed. Collecting the four official benchmark lots.", flush=True)
    benchmark = _json_bytes(dict(provenance=provenance, lots=_collect_cells(False, workers)))
    _ccr07_ordered_lots(benchmark)
    summary["provenance"] = dict(provenance, benchmark_sha256=sha256(benchmark).hexdigest())
    summary_bytes = _json_bytes(summary)
    if _preflight() != provenance:
        raise ValueError("Execution commit or audited input provenance changed before publication")
    OUTPUT.mkdir()
    (OUTPUT / "benchmark.json").write_bytes(benchmark)
    (OUTPUT / "summary.json").write_bytes(summary_bytes)
    print("Published expert feasibility results and 200 frozen benchmark scenarios.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        run_official(args.workers)
    except PrimaryGateFailure as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
