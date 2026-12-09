"""Replay frozen E1-v2 policies with longitudinal shields in SIM-1."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product, repeat
import json
from math import expm1, inf
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import torch

from ml.dataset.schema import file_sha256
from ml.eval.rollout import _finish_time, _fixed_policy
from ml.models.policy import OBS_TRANSFORM_VERSION, load_norm
from sim2d.expert import (
    _FOLLOW_GAP,
    _STOP_CLEARANCE,
    _brake_limit,
    _bumper_gap,
    _front_motion_factor,
    _has_lease,
    _progress,
)
from sim2d.params import load_vehicle_params
from sim2d.scenario import sample_scenario
from sim2d.sim import PolicyContext, PolicyFn, Status, run_episode
from sim2d.vehicle import VehicleState
from sim2d.world import Pose

from .report_e1_v2 import CONTACTS, metrics


THESIS = Path(__file__).resolve().parents[2]
SCENARIOS = Path(__file__).with_name("ccr05_scenarios.json")
RUNS = THESIS / "runs/e1_v2"
REFERENCE = THESIS / "results/e1_v2/summary.json"
OUTPUT = THESIS / "results/c3_shield_sim2d"
LOT_SIZES = {("rollout_eval", 5): 50, ("heldout_n10", 10): 80}
REGIMES = ("Uniform", "Curriculum", "Anti")
POLICY_SEEDS = range(5)
MODES = ("passthrough", "aegis_z1", "aegis_z1_follow")
UPDATE = 3603
MASK = (3,)
VETO_TOLERANCE = 1e-9
PARITY_FIELDS = ("physical_success", "admissibility_violation", "first_contact", "deadlock", "timeout")
EXPECTED_PARITY = len(REGIMES) * len(POLICY_SEEDS) * sum(LOT_SIZES.values())


class ShieldedPolicy:
    """Apply the EXP-1 stop and follow envelopes to PolicyNet's speed."""

    def __init__(self, policy: PolicyFn, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown shield mode: {mode}")
        self.policy = policy
        self.mode = mode
        self.active_ticks = 0
        self.veto_ticks = 0

    def __call__(
        self, state: VehicleState, obs: NDArray[np.float64], context: PolicyContext,
    ) -> tuple[float, float]:
        v_pol, delta_pol = self.policy(state, obs, context)
        # SIM-1 calls the policy only for active agents after their start delay.
        self.active_ticks += 1
        if self.mode == "passthrough":
            return v_pol, delta_pol

        route, world = context.route, context.world
        params = world.vehicle
        coast_per_speed = params.dt / expm1(params.dt / params.tau_v)
        coast = state.v_act * coast_per_speed
        factor = _front_motion_factor(params)

        # EXP-1 defines these two limits locally in expert_command.
        stop_limit = inf
        if not _has_lease(context.lease, context.arbiter):
            distance = world.front_to_stop_line(route.entry, Pose(state.x, state.y, state.theta))
            if distance >= 0.0:
                stop_limit = _brake_limit(distance - _STOP_CLEARANCE, coast, params, factor)

        follow_limit = inf
        leader = context.leader
        if self.mode == "aegis_z1_follow" and leader is not None:
            heading = route.pose_at(_progress(route, state.x, state.y)).theta
            gap = _bumper_gap(state, leader, heading, params)
            if gap < _FOLLOW_GAP + coast - leader.v_act * coast_per_speed:
                follow_limit = 0.0
            else:
                follow_limit = _brake_limit(gap - _FOLLOW_GAP, coast, params, factor)

        v_out = min(v_pol, stop_limit, follow_limit)
        self.veto_ticks += v_out < v_pol - VETO_TOLERANCE
        return v_out, delta_pol


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_lots() -> dict[tuple[str, int], list[int]]:
    listed = _read(SCENARIOS)["lists"]
    lots = {}
    for (split, n_agents), count in LOT_SIZES.items():
        seeds, = [row["seeds"] for row in listed if (row["split"], row["N"]) == (split, n_agents)]
        if len(seeds) != count or len(set(seeds)) != count or any(type(seed) is not int for seed in seeds):
            raise ValueError(f"Expected {count} distinct {split} episode seeds at N={n_agents}")
        lots[split, n_agents] = seeds
    return lots


def _load_checkpoints() -> tuple[dict[tuple[str, int], tuple[Path, str]], str]:
    dataset = THESIS / "data/d2"
    norm_path = dataset / "norm.json"
    manifest_path = dataset / "manifest.json"
    norm_digest = file_sha256(norm_path)
    if norm_digest != _read(manifest_path)["file_sha256"]["norm.json"]:
        raise ValueError("D2/train normalization differs from its manifest")
    norm = load_norm(norm_path)
    manifest_digest = file_sha256(manifest_path)
    rows = _read(RUNS / "training.json")["runs"]
    training = {(row["regime"], row["seed"]): row for row in rows}
    policies = tuple(product(REGIMES, POLICY_SEEDS))
    if len(rows) != len(policies) or training.keys() != set(policies):
        raise ValueError("Expected the 15 E1-v2 final policies")

    checkpoints = {}
    for regime, seed in policies:
        row = training[regime, seed]
        if (row["U"], row["manifest_sha256"], tuple(row["masked_obs_indices"])) != (UPDATE, manifest_digest, MASK):
            raise ValueError(f"Unexpected D2 training metadata for {regime}, seed={seed}")
        path = RUNS / row["checkpoint_paths"][str(UPDATE)]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        expected = dict(regime=regime, seed=seed, update=UPDATE, norm=norm, masked_obs_indices=MASK,
                        obs_transform_version=OBS_TRANSFORM_VERSION)
        if any(checkpoint.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected E1-v2 checkpoint metadata: {path}")
        checkpoints[regime, seed] = path, file_sha256(path)
    return checkpoints, norm_digest


def _reference_episodes(reference: dict, split: str, n_agents: int, seeds: list[int],
                        regime: str, policy_seed: int | None, update: int | None) -> list[dict]:
    block, = [row for row in reference["evaluations"]
              if (row["split"], row["regime"], row["policy_seed"], row["update"])
              == (split, regime, policy_seed, update)]
    episodes = [ep for ep in block["episodes"] if ep["n_agents"] == n_agents]
    if [ep["seed"] for ep in episodes] != seeds:
        raise ValueError(f"Frozen reference IDs differ for {split}, N={n_agents}, {regime}, seed={policy_seed}")
    return episodes


def _replay(seed: int, n_agents: int, path: Path, digest: str, mode: str) -> dict:
    shield = ShieldedPolicy(_fixed_policy(path, digest), mode)
    result = run_episode(sample_scenario(seed, n_agents), policy_fn=shield)
    return dict(
        seed=result.scenario.episode_seed, n_agents=len(result.scenario.agents),
        physical_success=result.success, admissibility_violation=not result.admitted,
        first_contact=result.first_contact, deadlock=result.deadlock,
        timeout=Status.TIMEOUT in result.outcomes.values(),
        finish_time=_finish_time(result, load_vehicle_params().dt),
        active_ticks=shield.active_ticks, veto_ticks=shield.veto_ticks,
    )


def _verify_parity(episodes: list[dict], frozen: list[dict], block: str) -> int:
    for actual, expected in zip(episodes, frozen, strict=True):
        if (actual["n_agents"], actual["seed"]) != (expected["n_agents"], expected["seed"]):
            raise ValueError(f"Passthrough episode ID differs in {block}: {actual['seed']}")
        differences = {field: (actual[field], expected[field])
                       for field in PARITY_FIELDS if actual[field] != expected[field]}
        if differences:
            raise ValueError(f"Passthrough mismatch in {block}, scenario={actual['seed']} "
                             f"(replay, frozen): {differences}")
    return len(episodes)


def _metrics(pairs: list[tuple[dict, dict]]) -> dict:
    active_ticks = sum(ep["active_ticks"] for ep, _ in pairs)
    veto_ticks = sum(ep["veto_ticks"] for ep, _ in pairs)
    veto_episodes = sum(ep["veto_ticks"] > 0 for ep, _ in pairs)
    return dict(
        **metrics(pairs), active_ticks=active_ticks, veto_ticks=veto_ticks, veto_episodes=veto_episodes,
        veto_tick_rate=veto_ticks / active_ticks, veto_episode_rate=veto_episodes / len(pairs),
    )


def _report(summary: dict) -> str:
    matched = f"{summary['parity']['matched']:,}".replace(",", ".")
    expected = f"{EXPECTED_PARITY:,}".replace(",", ".")
    lines = [
        "# C3-02 · PolicyNet D2 cu scut Z1 și Follow în SIM-1",
        "",
        "Evaluare pe loturile CCR-05 înghețate. Pentru fiecare mod și regim au fost evaluate "
        "cele cinci semințe de antrenare 0–4 la u=3603, cu normalizarea D2/train și masca "
        "`[3]` din checkpoint, fără zgomot DART.",
        "",
        f"Paritate `passthrough` cu E1-v2 **{matched}/{expected}**. "
        "Succesul fizic, abaterea de admisibilitate, primul contact, deadlock-ul și timeout-ul "
        "coincid pentru fiecare episod.",
        "",
        "Ratele de episod și de prim contact au ca numitor toate episoadele din rând. "
        "Timpul normalizat este media rapoartelor față de expert pe perechile cu succes fizic pentru ambele politici. "
        "Rata de veto pe tick folosește toate apelurile politicii după startul agentului. "
        "Rata de veto pe episod numără episoadele cu cel puțin un veto.",
    ]
    for (split, n_agents), count in LOT_SIZES.items():
        lines += [
            "",
            f"## N={n_agents} · `{split}`",
            "",
            f"Fiecare rând include {count * len(POLICY_SEEDS)} de episoade.",
            "",
            "| Regim | Mod | Succes fizic | Succes ∧ admisibil | Abatere admis. | Perete | Robot–robot | "
            "Simultan | Deadlock | Timeout | Timp norm. | Perechi | Veto/tick | Veto/episod |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        rows = [row for row in summary["evaluations"] if row["split"] == split]
        for row in rows:
            total = row["aggregate"]
            duration = total["normalized_time"]
            episode_rates = (
                total["physical_success"], total["success_and_admissible"], total["admissibility_violation"],
                *(total["first_contact"][kind] for kind in CONTACTS), total["deadlock"], total["timeout"],
            )
            cells = [
                row["regime"], f"`{row['mode']}`", *(f"{rate:.2%}" for rate in episode_rates),
                "—" if duration is None else f"{duration:.4f}", str(total["eligible_pairs"]),
                f"{total['veto_tick_rate']:.2%}", f"{total['veto_episode_rate']:.2%}",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _init_worker() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run(workers: int) -> None:
    reference = _read(REFERENCE)
    scenario_digest = file_sha256(SCENARIOS)
    if scenario_digest != reference["provenance"]["scenarios_sha256"]:
        raise ValueError("Scenario input differs from E1-v2")
    lots = _load_lots()
    checkpoints, norm_digest = _load_checkpoints()
    experts = {lot: _reference_episodes(reference, *lot, seeds, "expert", None, None)
               for lot, seeds in lots.items()}
    frozen = {(lot, regime, seed): _reference_episodes(reference, *lot, seeds, regime, seed, UPDATE)
              for lot, seeds in lots.items() for regime, seed in checkpoints}

    evaluations = {}
    parity_by_split = dict.fromkeys((split for split, _ in lots), 0)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=_init_worker) as pool:
        for mode, lot, (regime, seed) in product(MODES, lots, checkpoints):
            split, n_agents = lot
            path, digest = checkpoints[regime, seed]
            episodes = list(pool.map(_replay, lots[lot], repeat(n_agents), repeat(path), repeat(digest),
                                     repeat(mode), chunksize=2))
            label = f"{split} N={n_agents} {regime} seed={seed}"
            if mode == "passthrough":
                parity_by_split[split] += _verify_parity(episodes, frozen[lot, regime, seed], label)
                matched = sum(parity_by_split.values())
                if matched == EXPECTED_PARITY:
                    print(f"Passthrough parity: {matched}/{EXPECTED_PARITY}, 0 mismatches", flush=True)
            pairs = list(zip(episodes, experts[lot], strict=True))
            evaluations.setdefault((lot, regime, mode), {})[seed] = pairs
            print(f"{mode} {label}: {len(episodes)} episodes", flush=True)

    matched = sum(parity_by_split.values())
    if matched != EXPECTED_PARITY:
        raise ValueError(f"Incomplete passthrough parity: {matched}/{EXPECTED_PARITY}")
    blocks = []
    for lot, regime, mode in product(lots, REGIMES, MODES):
        by_seed = evaluations[lot, regime, mode]
        all_pairs = [pair for pairs in by_seed.values() for pair in pairs]
        blocks.append(dict(
            split=lot[0], n_agents=lot[1], mode=mode, regime=regime, aggregate=_metrics(all_pairs),
            by_seed={seed: dict(metrics=_metrics(pairs), episodes=[ep for ep, _ in pairs])
                     for seed, pairs in by_seed.items()},
        ))
    summary = dict(
        update=UPDATE, masked_obs_indices=list(MASK), dart_noise=False,
        provenance=dict(scenarios_sha256=scenario_digest, reference_sha256=file_sha256(REFERENCE),
                        training_sha256=file_sha256(RUNS / "training.json"), norm_sha256=norm_digest,
                        checkpoints=[dict(regime=regime, policy_seed=seed, path=str(path.relative_to(THESIS)),
                                          sha256=digest)
                                     for (regime, seed), (path, digest) in checkpoints.items()]),
        parity=dict(expected=EXPECTED_PARITY, matched=matched, mismatches=0, fields=list(PARITY_FIELDS),
                    by_split=parity_by_split),
        evaluations=blocks,
    )
    serialized = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    report = _report(summary)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(serialized, encoding="utf-8")
    (OUTPUT / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.workers)


if __name__ == "__main__":
    main()
