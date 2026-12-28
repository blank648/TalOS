"""Run a Definition of Done from the thesis directory."""

import argparse
import ast
from collections import deque
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from hashlib import file_digest, sha256
from importlib.machinery import EXTENSION_SUFFIXES
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml


THESIS = Path(__file__).resolve().parents[1]
REPO = THESIS.parent
REGISTRY = THESIS / "tools/dod_registry.yaml"
LOG = THESIS / "status/dod_log.jsonl"
CCR07_IDS = {"S1-00b", *(f"S1-{n:02d}" for n in range(24)), *(f"S2-{n:02d}" for n in range(1, 7)),
             *(f"CCR05-{n:02d}" for n in range(1, 5)), *(f"CCR06-{n:02d}" for n in range(1, 5)),
             *(f"CCR07-{n:02d}" for n in range(1, 5))}
CCR08_IDS = tuple(f"CCR08-{n:02d}" for n in range(1, 5))
CCR09_IDS = tuple(f"CCR09-{n:02d}" for n in range(1, 6))
IDS = CCR07_IDS | set(CCR08_IDS) | set(CCR09_IDS)


def load_registry():
    source = REGISTRY.read_bytes()
    _ccr08_registry_prefix(source)
    prefix = git("show", f"{CCR09_BASE}:{CCR08_REGISTRY}")
    if sha256(prefix).hexdigest() != CCR09_REGISTRY_PREFIX_SHA256 or not source.startswith(prefix):
        raise ValueError("The active registry must preserve the locked 47-ticket byte prefix.")
    if _registry_keys(source)[-len(CCR09_IDS):] != list(CCR09_IDS):
        raise ValueError("The active registry must append CCR09-01 through CCR09-05 in order.")
    _check_registry_ids(source, IDS)
    entries = yaml.safe_load(source)
    for ticket, entry in entries.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("title"), str) or not entry["title"].strip():
            raise ValueError(f"{ticket}: missing title")
        for field in ("allowed_paths", "commands"):
            values = entry.get(field)
            if not isinstance(values, list) or not values or not all(
                isinstance(value, str) and value.strip() for value in values
            ):
                raise ValueError(f"{ticket}: invalid {field}")
        for pattern in entry["allowed_paths"]:
            if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
                raise ValueError(f"{ticket}: expected repository-relative path: {pattern}")
    return entries


def _registry_keys(source):
    mapping = yaml.compose(source)
    if not isinstance(mapping, yaml.MappingNode):
        raise ValueError("The DoD registry must be a mapping.")
    return [key.value if isinstance(key, yaml.ScalarNode) else None for key, _ in mapping.value]


def _check_registry_ids(source, expected):
    keys = _registry_keys(source)
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"The DoD registry must define exactly {len(expected)} unique expected tickets.")


def git(*args):
    result = subprocess.run(["git", *args], cwd=REPO, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or f"git {args[0]} failed")
    return result.stdout


def check_ccr04_prereg():
    experiment = THESIS / "experiments/e1_curriculum"
    prereg = experiment / "prereg_ccr04.md"
    requirements = {
        "Design factorial 2×2 (CCR-04)": (
            "`()`", "`(3,)`", "exclusiv", "`obs56[3]`", "`z[..., 3] = 0`", "`u_{v,t-1}`",
            "`v̂_x = obs56[0]` rămâne activ în toate cele patru celule", "`ResidualOdomNet`",
        ),
        "Derivarea și paritatea D1 (DATA-1)": (
            "`tick * dt >= start_delay[agent]`", "`n_frames`", "`manifest.json`", "`norm.json`",
            "`D1/train`", "| `train` | 19.941 | 307.128 |", "| `val` | 1.590 | 29.272 |",
            "| `test` | 1.701 | 28.620 |", "| `heldout_n10` | 12.167 | 452.046 |",
        ),
        "Plan de antrenare și buget (CUR-1 și MODEL-1)": (
            "s ∈ {0, 1, 2, 3, 4}", "init_seed = batch_seed = s", "B = 256", "15 682",
            "AdamW(lr=1e-3, wd=1e-4)", "398/401/400", "|L| = 1199", "E_c = 2", "u = 3597",
            "360, 719, 1079, 1439, 1798, 2158, 2518, 2878, 3237, 3597",
            "20 antrenări `Uniform`", "71.940",
        ),
        "Lotul de rollout și contrastul primar": (
            "50 de scenarii", "rollout_eval", "N = 5", "N = 2", "T_max = 75 s", "u = 3597",
            "(D1 + mască [3]) − (D0 + mască vidă)", "cinci diferențe pereche",
            "IC 95% bootstrap percentilă pereche", "10.000", "rng = 0", "efectul nul sau negativ",
            "(S11 − S10) − (S01 − S00)",
        ),
        "Diagnostice de pornire și repornire": (
            "Prima pornire", "Prima repornire", "start_delay", "u_app.v > 0", "Z1", "liderului",
            "v >= 0.02 m/s", "<= 1.0 s", "v_cmd", "v_act", "eligibili", "blocați la final",
            "neevaluabilă", "deadlock", "coliziuni", "timeout",
        ),
        "Selecția brațului D1 pentru E1-full (S2-05)": (
            "N = 5", "u = 3597", "S_{D1,[3]} − S_{D1,∅}", "≤ 5,0 pp", "D1 + ∅", "D1 + mască [3]",
        ),
        "Protocol E1-full și evaluarea heldout_n10": (
            "Uniform", "Curriculum", "Anti", "cinci triplete", "U = 3597", "|L| = 1199",
            "batch_multiset_hash", "10 checkpoint-uri", "în memorie", "u = 1199", "u = 3597",
            "IC 95% bootstrap", "heldout_n10",
        ),
        "Transfer E3 și contractul ONNX": (
            "obs56-v1", "talos_core", "obs_builder", "/talos/obs", "z`-score", "wrapperului ONNX",
        ),
    }
    sections = dict(block.split("\n", 1) for block in prereg.read_text(encoding="utf-8").split("\n## ")[1:])
    for heading, required in requirements.items():
        if heading not in sections:
            raise ValueError(f"{prereg.name}: lipsește secțiunea {heading}")
        missing = [item for item in required if item not in sections[heading]]
        if missing:
            raise ValueError(f"{prereg.name}, {heading}: lipsesc {', '.join(missing)}")
    print("Secțiunile și valorile înghețate CCR-04 și E1-full sunt prezente.")

    baseline = experiment / "prereg.md"
    baseline_rel = baseline.relative_to(REPO).as_posix()
    frozen = git("show", f"refs/tags/milestone-2026-12-05:{baseline_rel}")
    if not (baseline.read_bytes() == frozen == git("show", f"HEAD:{baseline_rel}")
            == git("show", f":{baseline_rel}")):
        raise ValueError("prereg.md diferă de versiunea înghețată C1.")
    print("prereg.md coincide cu versiunea înghețată C1.")

    prereg_rel = prereg.relative_to(REPO).as_posix()
    if not (prereg.read_bytes() == git("show", f"HEAD:{prereg_rel}") == git("show", f":{prereg_rel}")):
        raise ValueError("prereg_ccr04.md trebuie verificat în forma comisă.")
    stamp = int(git("log", "-1", "--format=%ct", "HEAD", "--", prereg_rel))
    patterns = ("data/d1", "runs/ccr04*", "runs/e1_full*", "results/ccr04*", "results/e1_full*")
    tracked_stamps = git("log", "--full-history", "--format=%ct", "HEAD", "--",
                         *(f"thesis/{pattern}" for pattern in patterns)).split()
    if tracked_stamps and min(map(int, tracked_stamps)) <= stamp:
        raise ValueError("Istoricul Git conține artefacte D1/CCR-04/E1-full anterioare preînregistrării.")
    for pattern in patterns:
        for root in THESIS.glob(pattern):
            artifacts = root.rglob("*") if root.is_dir() else (root,)
            for artifact in artifacts:
                if artifact.is_file() and artifact.stat().st_mtime_ns <= stamp * 10**9:
                    raise ValueError(f"Artefactul {artifact.relative_to(THESIS)} nu este ulterior preînregistrării.")
    print("Precedența preînregistrării este validă în Git și pe disc.")


CCR05_BASE = "32030855a80c65692937fd875b08bac68edff551"
CCR05_A = "f8b8c4683dd597096e26e094660575df228bfeb9"
CCR05_EXPERIMENT = Path("thesis/experiments/e1_curriculum")
CCR05_INPUT = (CCR05_EXPERIMENT / "ccr05_scenarios.json").as_posix()
CCR05_OUTPUTS = ("data/d2*", "runs/d2*", "runs/ccr05*", "runs/e1_v2*", "runs/e1-v2*",
                 "results/d2*", "results/ccr05*", "results/e1_v2*", "results/e1-v2*")


def check_ccr05_prereg(*, require_empty=True, run=None, evaluations=None):
    """Call before writing D2. Return (run provenance, ordered benchmark IDs).

    Downstream consumers and post-run audits use require_empty=False. The evaluator
    takes its inputs from the returned lists. For its DoD, pass the recorded run and
    its evaluation blocks with the actual per-episode IDs at each measurement.
    """
    head = git("rev-parse", "HEAD").decode().strip()
    if head == CCR05_A or git("merge-base", CCR05_A, head).decode().strip() != CCR05_A:
        raise ValueError("Commitul preregistrării trebuie să fie strămoș strict al execuției.")
    prereg = (CCR05_EXPERIMENT / "prereg_ccr05.md").as_posix()
    if (git("rev-parse", CCR05_A + "^").decode().strip() != CCR05_BASE
            or set(changed_files(CCR05_A, CCR05_BASE)) != {prereg, CCR05_INPUT}):
        raise ValueError("Commitul A trebuie să izoleze preregistrarea și listele CCR-05.")

    # Compare disk, index and execution tree with the immutable contract commits.
    frozen = {}
    for path, ref in [(prereg, CCR05_A), (CCR05_INPUT, CCR05_A),
                      (str(CCR05_EXPERIMENT / "prereg.md"), CCR05_BASE),
                      (str(CCR05_EXPERIMENT / "prereg_ccr04.md"), CCR05_BASE)]:
        data = (REPO / path).read_bytes()
        if not (data == git("show", f"{ref}:{path}") == git("show", f"HEAD:{path}")
                == git("show", f":{path}")):
            raise ValueError(f"{path} diferă de contractul comis.")
        frozen[path] = data
    # The digest pins every section and every value, including boundary inequalities.
    prereg_hash = sha256(frozen[prereg]).hexdigest()
    lot_hash = sha256(frozen[CCR05_INPUT]).hexdigest()
    if (prereg_hash != "6275515522e38c56ae1c93ef3d76e86b4a5edfc3840b78a486e839a80f6dc8a6"
            or lot_hash != "b6dbc8a142124795efd7247acf91be94ab1e6a9bd53691318741b82927ac8224"
            or lot_hash.encode() not in frozen[prereg]):
        raise ValueError("Hash neconform pentru preregistrarea CCR-05 sau listele sale.")

    paths = [f"thesis/{pattern}" for pattern in CCR05_OUTPUTS]
    # Check ancestry rather than timestamps. Include merged side branches and deletions.
    for commit in git("log", "--full-history", "--format=%H", head, "--", *paths).decode().split():
        if require_empty or commit == CCR05_A or git("merge-base", commit, CCR05_A).decode().strip() != CCR05_A:
            raise ValueError(f"Artefact oficial D2/E1-v2 preexistent în Git la {commit}.")
    if require_empty:
        for pattern in CCR05_OUTPUTS:
            for path in THESIS.glob(pattern):
                raise ValueError(f"Destinația oficială există deja: {path.relative_to(THESIS)}.")

    lots = {}
    for group in json.loads(frozen[CCR05_INPUT])["lists"]:
        lots.setdefault(group["split"], []).extend((group["N"], seed) for seed in group["seeds"])
    provenance = dict(execution_commit=head, prereg_commit=CCR05_A, prereg_sha256=prereg_hash,
                      scenario_input=CCR05_INPUT, scenarios_sha256=lot_hash)
    if run is not None:
        execution = run["execution_commit"]
        if (git("rev-parse", "--verify", "--end-of-options", execution + "^{commit}").decode().strip() != execution
                or execution == CCR05_A or git("merge-base", CCR05_A, execution).decode().strip() != CCR05_A
                or git("merge-base", execution, head).decode().strip() != execution):
            raise ValueError("SHA de execuție invalid pentru rularea oficială.")
        expected = dict(provenance, execution_commit=execution)
        if any(run.get(key) != value for key, value in expected.items()):
            raise ValueError("Proveniența rulării diferă de preregistrare.")
    if evaluations is not None:
        if run is None or not evaluations:
            raise ValueError("Lipsesc proveniența sau evaluările oficiale.")
        for block in evaluations:
            ids = [(row["n_agents"], row["seed"]) for row in block["episodes"]]
            if block["split"] not in lots or ids != lots[block["split"]]:
                raise ValueError("Identificatorii evaluați diferă de intrarea istorică ordonată.")
    return provenance, lots


def _check_command_syntax(tickets):
    entries = load_registry()
    for ticket in tickets:
        for command in entries[ticket]["commands"]:
            subprocess.run(["/bin/sh", "-n"], input=command, text=True, check=True)
            if "<<'PY'" in command:
                body = command.split("<<'PY'\n", 1)[1].removesuffix("\nPY")
                ast.parse(body, filename=ticket)


def check_ccr05_command_syntax():
    """Parse future shell commands and embedded Python without executing them."""
    _check_command_syntax(("CCR05-02", "CCR05-03", "CCR05-04"))
    print("Sintaxă validă pentru comenzile CCR05-02…04 (shell și Python).")


CCR06_BASE = "b87974e3d92efbc561f379d023897098d23c6630"
CCR06_A = "a1e2e4b235a02dda06e8b313de92f997f6aa1752"
CCR06_PREREG = "thesis/experiments/e3_distillation/prereg_ccr06.md"
CCR06_PREREG_SHA256 = "e50b87656ea18e47a714ccc87c9667066e51ba89b96ffd7fae80ca84e4b4848e"
CCR06_OUTPUTS = ("runs/e3*", "results/e3*")
CCR06_D2_INPUTS = {
    "thesis/data/d2/manifest.json": "11578673d90598c8b18c1722577cf6d9bb0453f3f9b9e9aa3551189c7951ce16",
    "thesis/data/d2/norm.json": "5f0cefaf9305a4ba6004b9bfe1113ea17d4c4e9471f04feb7f6e7be233966fcb",
}


def check_ccr06_prereg(require_empty=True, run=None, evaluations=None):
    """Return (provenance, ordered IDs by (split, N)).

    Check empty destinations before the first official write. Later consumers
    pass require_empty=False and audit the recorded run and its episode rows.
    """
    head = git("rev-parse", "HEAD").decode().strip()
    if head == CCR06_A or git("merge-base", CCR06_A, head).decode().strip() != CCR06_A:
        raise ValueError("Commitul preregistrării CCR-06 trebuie să fie strămoș strict al execuției.")
    if (git("rev-list", "--parents", "-n", "1", CCR06_A).decode().split() != [CCR06_A, CCR06_BASE]
            or changed_files(CCR06_A, CCR06_BASE) != [CCR06_PREREG]):
        raise ValueError("Commitul A trebuie să izoleze preregistrarea CCR-06.")

    execution = head
    if run is not None:
        execution = run.get("execution_commit")
        if (not isinstance(execution, str)
                or git("rev-parse", "--verify", "--end-of-options", execution + "^{commit}").decode().strip() != execution
                or execution == CCR06_A or git("merge-base", CCR06_A, execution).decode().strip() != CCR06_A
                or git("merge-base", execution, head).decode().strip() != execution):
            raise ValueError("SHA de execuție invalid pentru rularea oficială CCR-06.")

    prior_preregs = [(CCR05_EXPERIMENT / name).as_posix()
                     for name in ("prereg.md", "prereg_ccr04.md", "prereg_ccr05.md")]
    frozen = {}
    for path in (CCR06_PREREG, *prior_preregs, CCR05_INPUT):
        ref = CCR06_A if path == CCR06_PREREG else CCR06_BASE
        data = (REPO / path).read_bytes()
        if not (data == git("show", f"{ref}:{path}") == git("show", f"HEAD:{path}")
                == git("show", f":{path}")):
            raise ValueError(f"{path} diferă de contractul comis.")
        if execution != head and data != git("show", f"{execution}:{path}"):
            raise ValueError(f"{path} diferă la commitul de execuție.")
        frozen[path] = data
    prereg_hash = sha256(frozen[CCR06_PREREG]).hexdigest()
    ccr05_hash = sha256(frozen[prior_preregs[-1]]).hexdigest()
    lot_hash = sha256(frozen[CCR05_INPUT]).hexdigest()
    if (prereg_hash != CCR06_PREREG_SHA256
            or ccr05_hash != "6275515522e38c56ae1c93ef3d76e86b4a5edfc3840b78a486e839a80f6dc8a6"
            or lot_hash != "b6dbc8a142124795efd7247acf91be94ab1e6a9bd53691318741b82927ac8224"):
        raise ValueError("Hash neconform pentru preregistrările CCR-06 / CCR-05 sau loturile CCR-05.")
    for path, digest in CCR06_D2_INPUTS.items():
        if sha256((REPO / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash neconform pentru intrarea D2 înghețată {path}.")

    paths = [f"thesis/{pattern}" for pattern in CCR06_OUTPUTS]
    for commit in git("log", "--full-history", "--format=%H", head, "--", *paths).decode().split():
        if require_empty or commit == CCR06_A or git("merge-base", commit, CCR06_A).decode().strip() != CCR06_A:
            raise ValueError(f"Artefact oficial E3 preexistent în Git la {commit}.")
    if require_empty:
        if git("ls-files", "-z", "--", *paths):
            raise ValueError("Indexul Git conține artefacte oficiale E3.")
        for pattern in CCR06_OUTPUTS:
            for path in THESIS.glob(pattern):
                raise ValueError(f"Destinația oficială există deja: {path.relative_to(THESIS)}.")

    lots = {(group["split"], group["N"]): [(group["N"], seed) for seed in group["seeds"]]
            for group in json.loads(frozen[CCR05_INPUT])["lists"]}
    provenance = dict(
        execution_commit=head, prereg_commit=CCR06_A, prereg_sha256=prereg_hash,
        ccr05_prereg_sha256=ccr05_hash, scenario_input=CCR05_INPUT, scenarios_sha256=lot_hash,
        manifest_sha256=CCR06_D2_INPUTS["thesis/data/d2/manifest.json"],
        norm_sha256=CCR06_D2_INPUTS["thesis/data/d2/norm.json"],
    )
    if run is not None:
        expected = dict(provenance, execution_commit=execution)
        if any(run.get(key) != value for key, value in expected.items()):
            raise ValueError("Proveniența rulării diferă de preregistrarea CCR-06.")
    if evaluations is not None:
        if run is None or not evaluations:
            raise ValueError("Lipsesc proveniența sau evaluările oficiale E3.")
        for block in evaluations:
            lot = block["split"], block["n_agents"]
            ids = [(row["n_agents"], row["seed"]) for row in block["episodes"]]
            if lot not in lots or ids != lots[lot]:
                raise ValueError("Identificatorii evaluați diferă de intrarea CCR-05 ordonată.")
    return provenance, lots


def check_ccr06_command_syntax():
    """Parse future shell commands and embedded Python without executing them."""
    _check_command_syntax(("CCR06-02", "CCR06-03", "CCR06-04"))
    print("Sintaxă validă pentru comenzile CCR06-02…04 (shell și Python).")


CCR07_BASE = "14e9bba86aa8193d8276719cba6c3b3f13870248"
CCR07_A = "905889ab4a7f3a4c2a8ce6a4022394d5cf45764c"
CCR07_PREREG = "thesis/experiments/e2_topo/prereg_ccr07.md"
CCR07_PREREG_SHA256 = "048a7594bd025657670686c64ef5295fa22318cabed9b2e22dcc2336028935f5"
CCR07A = "6e74fa4c1794fca9d2797c2f541103bf180cd149"
CCR07A_AMENDMENT = "thesis/experiments/e2_topo/amendment_ccr07a.md"
CCR07A_SHA256 = "ccf97f70399bf81a94bdf24b187a0556581246c491edc72077a510e2ccf6dbc3"
CCR07A_BUDGET_DISCLOSURE = (
    "The 3-way and frozen 4-way evaluations use primary deadlines of 48 s for two agents and 75 s for five "
    "agents. Under CCR-07a, the 5-way evaluations use 60 s and 105 s, respectively, so comparisons with the "
    "frozen 4-way reference include unequal time budgets."
)
CCR07_OUTPUTS = ("runs/e2_topo*", "results/e2_topo*", "results/e0_topo*")
CCR07_FILE_LOCKS = {
    "thesis/data/d2/manifest.json": "11578673d90598c8b18c1722577cf6d9bb0453f3f9b9e9aa3551189c7951ce16",
    "thesis/data/d2/norm.json": "5f0cefaf9305a4ba6004b9bfe1113ea17d4c4e9471f04feb7f6e7be233966fcb",
    "thesis/runs/e1_v2/training.json": "1f6bc07879314ab3d6185c2def182b07feead0eff94fbb720c417ab97414185d",
    "thesis/sim2d/world.py": "4cceb9a11f331bd7805422c068543250b280d4ec51eac675b3130c7bd1911d1d",
    "workspace/src/talos_core/src/obs.cpp": "c3f9d5474b8367e6d623976a07fb5c785f5d239d8d4daa85922a8438f605c3e3",
    "thesis/talos_py/bindings.cpp": "437439aa6bc5e614a99d0337c57c7124f90439285d279d1d635afe8e41bb9219",
    "thesis/results/e1_v2/summary.json": "e2672eb2fbbd32f4651259e5b9fbc8d6830dc199046b8938a7dedb8e51606b6f",
    "thesis/results/c3_shield_sim2d/summary.json": "56b50ef1090e18e58a24cc6b1d4a54135c5bf04ebc88772fce9dbc8a723321e7",
    "thesis/experiments/e1_curriculum/ccr05_scenarios.json": (
        "b6dbc8a142124795efd7247acf91be94ab1e6a9bd53691318741b82927ac8224"
    ),
}
CCR07_TREE_LOCKS = {
    "data/d2": (11, "3f212e8d808dfb9263ce32bbf1e32febf5de06fdb74727bd6ccd981996447bb2"),
    "results/e1_v2": (4, "3356680f2aaf47c0b6ad2940f5653b37555590b1af8452dc94241b6352bd2e91"),
    "results/c3_shield_sim2d": (2, "094e4b602bedcc7b9157548b536b523bd87b5085a7a8120f02d776a29813a3e4"),
}
CCR07_CHECKPOINTS_SHA256 = "6efaae5821bb7e417d0497701d9df0da2b1c5fd6dbecdc4caa01e81096e5e354"
CCR07_BASES = {"topo_3way": 11_000_000, "topo_5way": 12_000_000}
CCR07_CELLS = tuple(product(CCR07_BASES, (2, 5)))
CCR07_REGIMES = ("Curriculum", "Uniform", "Anti")
CCR07_MODES = ("passthrough", "aegis_z1_follow")
CCR07_BENCHMARK = "thesis/results/e0_topo/benchmark.json"
CCR07_RUN = "thesis/runs/e2_topo/evaluations.json"
CCR07_VERDICTS = ("NO RE-TRAINING REQUIRED", "MULTI-TOPOLOGY RE-TRAINING RECOMMENDED")
CCR07_LIMITATION = (
    "The paired bootstrap resamples five matched training seeds while conditioning on each fixed set of "
    "50 expert-admitted scenarios. The resulting intervals have limited resolution and may underestimate "
    "uncertainty arising from scenario selection and admission. Ten thousand bootstrap replications improve "
    "numerical stability but do not increase the number of independent training seeds. These intervals should "
    "be interpreted as exploratory evidence."
)


def _ccr07_safe_path(root, relative):
    """Resolve a relative path under a trusted root, rejecting symlinks."""
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"CCR-07 path escapes its root: {relative}")
    path = root
    for part in relative.parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"CCR-07 does not allow symlinks: {path}")
    return path


def _ccr07_file_hash(path):
    if not path.is_file():
        raise ValueError(f"CCR-07 expected a regular file: {path}")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _ccr07_inventory(root):
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"CCR-07 does not allow symlinks: {path}")
        if not path.is_dir():
            files[path.relative_to(root).as_posix()] = _ccr07_file_hash(path)
    return files


def _ccr07_collection_sha256(files):
    records = "".join(f"{digest}  {path}\n" for path, digest in sorted(files.items()))
    return sha256(records.encode("utf-8")).hexdigest()


def _ccr07_frozen_inputs(execution):
    """Verify protected source, dataset inventories, and checkpoint metadata."""
    import torch

    tests_and_preregs = [
        path for path in git("ls-tree", "-r", "--name-only", "-z", CCR07_BASE, "thesis").decode().split("\0")
        if path.startswith("thesis/tests/") or fnmatchcase(Path(path).name, "prereg*.md")
    ]
    tracked = [
        "workspace/src/talos_core", "thesis/data/d0", "thesis/data/d1", "thesis/data/d2",
        "thesis/runs/e1_v2", *CCR07_FILE_LOCKS,
        *(f"thesis/{path}" for path in CCR07_TREE_LOCKS), *tests_and_preregs,
    ]
    for refs in ((CCR07_BASE, execution), (CCR07_BASE, "HEAD"), ("--cached", CCR07_BASE), ()):
        delta = git("diff", "--name-only", "-z", "--no-ext-diff", *refs, "--", *tracked)
        if delta:
            paths = [os.fsdecode(path) for path in delta.split(b"\0") if path]
            raise ValueError(f"CCR-07 protected tracked files changed: {', '.join(paths)}")
    if git("ls-files", "--others", "--exclude-standard", "-z", "--", "workspace/src/talos_core"):
        raise ValueError("CCR-07 found untracked additions to talos_core.")

    for name, digest in CCR07_FILE_LOCKS.items():
        if _ccr07_file_hash(_ccr07_safe_path(REPO, name)) != digest:
            raise ValueError(f"CCR-07 frozen file SHA-256 mismatch: {name}")
    datasets = {}
    for name in ("d0", "d1", "d2"):
        directory = _ccr07_safe_path(REPO, f"thesis/data/{name}")
        files = _ccr07_inventory(directory)
        datasets[name] = files.pop("manifest.json")
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if files != manifest["file_sha256"]:
            raise ValueError(f"CCR-07 dataset inventory mismatch: {name}")
    d2 = json.loads((THESIS / "data/d2/manifest.json").read_bytes())
    if d2["source_manifest_sha256"] != {name: datasets[name] for name in ("d0", "d1")}:
        raise ValueError("CCR-07 D0 or D1 manifest differs from the frozen D2 source inventory.")
    for name, (size, expected_digest) in CCR07_TREE_LOCKS.items():
        files = _ccr07_inventory(_ccr07_safe_path(REPO, f"thesis/{name}"))
        relative = {f"{name}/{path}": digest for path, digest in files.items()}
        if len(relative) != size or _ccr07_collection_sha256(relative) != expected_digest:
            raise ValueError(f"CCR-07 tree SHA-256 mismatch: {name}")

    training = json.loads((THESIS / "runs/e1_v2/training.json").read_bytes())["runs"]
    reference = json.loads((THESIS / "results/c3_shield_sim2d/summary.json").read_bytes())
    references = reference["provenance"]["checkpoints"]
    expected_keys = set(product(CCR07_REGIMES, range(5)))
    trained = {(row["regime"], row["seed"]): row for row in training}
    frozen = {(row["regime"], row["policy_seed"]): row for row in references}
    if len(training) != len(references) or len(training) != 15 or trained.keys() != frozen.keys():
        raise ValueError("CCR-07 checkpoint inventories do not agree.")
    if frozen.keys() != expected_keys or reference["update"] != 3603:
        raise ValueError("CCR-07 checkpoints must cover all 15 regime and seed combinations at update 3603.")
    norm = json.loads((THESIS / "data/d2/norm.json").read_bytes())
    hashes, files = {}, {}
    for key, row in frozen.items():
        source = trained[key]
        name = f"runs/e1_v2/{source['checkpoint_paths']['3603']}"
        if name != row["path"] or name in files:
            raise ValueError(f"CCR-07 checkpoint path mismatch: {key}")
        path = _ccr07_safe_path(REPO, f"thesis/{name}")
        digest = _ccr07_file_hash(path)
        if digest != row["sha256"]:
            raise ValueError(f"CCR-07 checkpoint SHA-256 mismatch: {name}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (source["U"], source["masked_obs_indices"], source["obs_transform_version"], source["manifest_sha256"]) != (
            3603, [3], "zscore-mask-v1", datasets["d2"],
        ) or (checkpoint["regime"], checkpoint["seed"], checkpoint["update"], checkpoint["norm"],
              checkpoint["masked_obs_indices"], checkpoint["obs_transform_version"]) != (
            *key, 3603, norm, (3,), "zscore-mask-v1",
        ):
            raise ValueError(f"CCR-07 checkpoint metadata mismatch: {name}")
        hashes[key] = digest
        files[name] = digest
    if _ccr07_collection_sha256(files) != CCR07_CHECKPOINTS_SHA256:
        raise ValueError("CCR-07 checkpoint collection SHA-256 mismatch.")
    return hashes, datasets


_NON_ENGLISH_MARKERS = re.compile(
    r"[\u0103\u00e2\u00ee\u0219\u021b\u015f\u0163]|"
    r"\b(?:aprobat|aprobata|artefacte|avem|comenzi|fara|fisier|gresit|intrari|lipsesc|"
    r"preregistrare|pentru|rulare|rularii|sunt|trebuie|verifica|verificare)\b",
    re.IGNORECASE,
)


def _ccr07_check_english():
    """Audit the historical CCR-07 registry and English prose."""
    snapshot = _ccr08_registry_prefix(REGISTRY.read_bytes())
    old_registry = git("show", f"{CCR07_BASE}:thesis/tools/dod_registry.yaml")
    if not snapshot.startswith(old_registry):
        raise ValueError("CCR-07 must preserve the previous 39 registry entries byte for byte.")
    _check_registry_ids(snapshot, CCR07_IDS)
    dod = THESIS / "tools/dod.py"
    added_dod = _added_lines(dod.relative_to(REPO), CCR07_BASE, CCR08_BASE)
    prose = {REGISTRY: snapshot[len(old_registry):].decode("utf-8"),
             dod: "\n".join(line for line in added_dod if not line.lstrip().startswith('r"'))}
    roots = ("experiments/e2_topo", "results/e0_topo", "results/e2_topo")
    paths = {path for root in roots for path in (THESIS / root).rglob("*")
             if path.suffix in (".md", ".py", ".json", ".jsonl", ".yaml", ".yml", ".txt")}
    paths.update(path for root in ("sim2d", "ml", "tests") for path in (THESIS / root).rglob("*topo*.py"))
    for path in sorted(paths):
        source = _ccr07_safe_path(REPO, path.relative_to(REPO)).read_text(encoding="utf-8")
        if path.suffix == ".py":
            source += "\n" + "\n".join(
                ast.get_docstring(node, clean=False) or "" for node in ast.walk(ast.parse(source, filename=str(path)))
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            )
        prose[path] = source
    for path, source in prose.items():
        if _NON_ENGLISH_MARKERS.search(source):
            raise ValueError(f"CCR-07 requires English prose: {path.relative_to(REPO)}")


def _ccr07_check_outputs(head, require_empty):
    paths = [f"thesis/{pattern}" for pattern in CCR07_OUTPUTS]
    for commit in git("log", "--full-history", "--format=%H", head, "--", *paths).decode().split():
        if require_empty or commit == CCR07A or git("merge-base", CCR07A, commit).decode().strip() != CCR07A:
            raise ValueError(f"CCR-07 found a preexisting official output in Git at {commit}.")
    if require_empty and git("ls-files", "-z", "--", *paths):
        raise ValueError("CCR-07 found official output paths in the Git index.")
    for pattern in CCR07_OUTPUTS:
        parent = _ccr07_safe_path(REPO, f"thesis/{Path(pattern).parent}")
        for path in parent.glob(Path(pattern).name):
            if require_empty or path.is_symlink() or any(child.is_symlink() for child in path.rglob("*")):
                raise ValueError(f"CCR-07 found an occupied or unsafe output path: {path.relative_to(REPO)}")


def _ccr07_ordered_lots(data):
    """Read benchmark lots keyed by topology and fleet size, with attempts in seed order."""
    lots = {}
    for lot in json.loads(data)["lots"]:
        topology, n = key = lot["topology"], lot["n_agents"]
        if type(n) is not int or key not in CCR07_CELLS or key in lots:
            raise ValueError(f"CCR-07 invalid or duplicate benchmark lot: {key}")
        attempted = lot["attempts"]
        seeds = []
        for i, attempt in enumerate(attempted):
            expected = CCR07_BASES[topology] + 2 * i + int(n == 5)
            if (i >= 250_000 or type(attempt["seed"]) is not int or attempt["seed"] != expected
                    or type(attempt["admitted"]) is not bool or len(seeds) == 50):
                raise ValueError(f"CCR-07 invalid benchmark attempt sequence: {key}")
            if attempt["admitted"]:
                seeds.append(expected)
            elif not isinstance(attempt["rejection_reason"], str) or not attempt["rejection_reason"].strip():
                raise ValueError(f"CCR-07 missing benchmark rejection cause: {key}")
        ids = lot["scenario_ids"]
        if len(seeds) != 50 or ids != seeds or any(type(seed) is not int for seed in ids):
            raise ValueError(f"CCR-07 benchmark must contain 50 admitted scenario IDs in order: {key}")
        lots[key] = seeds
    if lots.keys() != set(CCR07_CELLS):
        raise ValueError("CCR-07 benchmark must contain all four topology and fleet size combinations.")
    return lots


def _ccr07_check_evaluation_order(evaluations, lots, checkpoints):
    """Validate every policy block and one expert block per lot against the ordered benchmark."""
    expected = {(topology, n, regime, seed, mode)
                for (topology, n), regime, seed, mode in product(lots, CCR07_REGIMES, range(5), CCR07_MODES)}
    expected.update((topology, n, "expert", None, "expert") for topology, n in lots)
    seen = set()
    for block in evaluations:
        topology, n, regime, seed, mode = key = (
            block["topology"], block["n_agents"], block["regime"], block["policy_seed"], block["mode"],
        )
        if (type(n) is not int or (seed is not None and type(seed) is not int)
                or key not in expected or key in seen):
            raise ValueError(f"CCR-07 invalid or duplicate evaluation cell: {key}")
        seen.add(key)
        if regime != "expert" and (
            block["checkpoint_sha256"], block["update"], block["masked_obs_indices"], block["obs_transform_version"],
            block["norm_sha256"], block["eval_mode"] is True, block["training_updates"], block["dart_noise"],
            block["readmission_attempts"], type(block["readmission_attempts"]),
        ) != (checkpoints[regime, seed], 3603, [3], "zscore-mask-v1",
              CCR07_FILE_LOCKS["thesis/data/d2/norm.json"], True, 0, 0, 0, int):
            raise ValueError(f"CCR-07 policy provenance or readmission mismatch: {key}")
        ids = []
        for row in block["episodes"]:
            if row["topology"] != topology or type(row["n_agents"]) is not int or row["n_agents"] != n:
                raise ValueError(f"CCR-07 episode topology or fleet size mismatch: {key}")
            if type(row["seed"]) is not int:
                raise ValueError(f"CCR-07 episode seed must be an integer: {key}")
            ids.append(row["seed"])
        if ids != lots[topology, n]:
            raise ValueError(f"CCR-07 evaluation scenario IDs differ from the ordered benchmark: {key}")
    if seen != expected:
        raise ValueError("CCR-07 is missing policy or expert evaluation cells.")


def check_ccr07_prereg(*, require_empty=True, run=None, evaluations=None):
    """Verify CCR-07 provenance and return it with any frozen ordered E2-topo lots."""
    import talos_py

    head = git("rev-parse", "HEAD").decode().strip()
    execution = head if run is None else run.get("execution_commit")
    if (not isinstance(execution, str) or re.fullmatch(r"[a-f0-9]{40}", execution) is None
            or CCR07_A == CCR07A or git("merge-base", CCR07_A, CCR07A).decode().strip() != CCR07_A
            or execution == CCR07A or git("merge-base", CCR07A, execution).decode().strip() != CCR07A
            or git("merge-base", execution, head).decode().strip() != execution):
        raise ValueError("CCR-07 requires strict ancestry from Commit A to CCR-07a to execution at or before HEAD.")
    if (git("rev-list", "--parents", "-n", "1", CCR07_A).decode().split() != [CCR07_A, CCR07_BASE]
            or changed_files(CCR07_A, CCR07_BASE) != [CCR07_PREREG]):
        raise ValueError("CCR-07 Commit A must isolate the preregistration on the audited base.")
    amendment_parents = git("rev-list", "--parents", "-n", "1", CCR07A).decode().split()[1:]
    if len(amendment_parents) != 1 or changed_files(CCR07A, amendment_parents[0]) != [CCR07A_AMENDMENT]:
        raise ValueError("CCR-07a must isolate the amendment in a single-parent commit.")
    prereg = _ccr07_safe_path(REPO, CCR07_PREREG).read_bytes()
    prereg_hash = sha256(prereg).hexdigest()
    if prereg_hash != CCR07_PREREG_SHA256 or any(
        git("show", f"{ref}:{CCR07_PREREG}") != prereg for ref in (CCR07_A, CCR07A, execution, head, "")
    ):
        raise ValueError("CCR-07 preregistration SHA-256 or Git contents differ from Commit A.")
    amendment = _ccr07_safe_path(REPO, CCR07A_AMENDMENT).read_bytes()
    amendment_hash = sha256(amendment).hexdigest()
    if amendment_hash != CCR07A_SHA256 or any(
        git("show", f"{ref}:{CCR07A_AMENDMENT}") != amendment for ref in (CCR07A, execution, head, "")
    ):
        raise ValueError("CCR-07a amendment SHA-256 or Git contents differ from the isolated amendment commit.")
    _ccr07_check_outputs(head, require_empty)
    checkpoints, datasets = _ccr07_frozen_inputs(execution)
    _ccr07_check_english()
    binary = Path(talos_py.__file__).resolve()
    if not any(binary.name.endswith(suffix) for suffix in EXTENSION_SUFFIXES):
        raise ValueError("CCR-07 expected a compiled talos_py extension.")
    provenance = dict(
        execution_commit=execution, prereg_commit=CCR07_A, prereg_sha256=prereg_hash,
        amendment_commit=CCR07A, amendment_sha256=amendment_hash,
        base_commit=CCR07_BASE, file_sha256=CCR07_FILE_LOCKS,
        tree_sha256={name: digest for name, (_, digest) in CCR07_TREE_LOCKS.items()},
        dataset_manifest_sha256=datasets, checkpoints_sha256=CCR07_CHECKPOINTS_SHA256,
        talos_py_version=getattr(talos_py, "__version__", talos_py.Obs56Result.obs_version),
        talos_py_binary_sha256=_ccr07_file_hash(binary),
    )
    lots = {}
    benchmark = _ccr07_safe_path(REPO, CCR07_BENCHMARK)
    if not require_empty and benchmark.exists():
        data = benchmark.read_bytes()
        lots = _ccr07_ordered_lots(data)
        provenance["benchmark_sha256"] = sha256(data).hexdigest()
        if evaluations is not None and any(
            git("show", f"{ref}:{CCR07_BENCHMARK}") != data for ref in (execution, head, "")
        ):
            raise ValueError("CCR-07 official evaluations require the unchanged, committed benchmark.")
    if run is not None and any(run.get(key) != value for key, value in provenance.items()):
        raise ValueError("CCR-07 recorded run provenance differs from the audited inputs.")
    if evaluations is not None:
        if run is None or not lots:
            raise ValueError("CCR-07 ordered evaluation validation requires provenance and a frozen benchmark.")
        _ccr07_check_evaluation_order(evaluations, lots, checkpoints)
    return provenance, lots


def check_ccr07_command_syntax():
    """Parse future CCR-07 shell commands and embedded Python without executing them."""
    _check_command_syntax(("CCR07-02", "CCR07-03", "CCR07-04"))
    print("CCR07-02 through CCR07-04 shell and Python command syntax is valid.")


def _ccr07_audit_physical_outcome(row, deadline):
    flags = ("physical_success", "collision", "deadlock", "timeout")
    assert all(type(row[field]) is bool for field in flags)
    assert row["first_contact"] in (None, "wall", "robot_robot", "simultaneous")
    assert row["collision"] == (row["first_contact"] is not None)
    if row["physical_success"]:
        assert not any(row[field] for field in flags[1:])
        assert 0 < row["finish_time"] <= deadline
    else:
        assert row["finish_time"] is None


def audit_ccr07_e0(summary):
    """Recompute the expert feasibility gate at the primary deadline."""
    assert summary["max_attempts"] == 128
    cells = {(cell["topology"], cell["n_agents"]): cell for cell in summary["cells"]}
    assert len(summary["cells"]) == 4 and cells.keys() == set(CCR07_CELLS)
    for (topology, n), cell in cells.items():
        five_way = topology == "topo_5way"
        short, long = 30 + 9 * n, 30 + 15 * n
        primary, diagnostic = (long, short) if five_way else (short, long)
        assert cell["primary_deadline_s"] == primary
        assert cell["diagnostic_deadline_s"] == diagnostic
        assert cell["max_attempts"] == 128
        attempts = cell["attempts"]
        admitted = []
        since_admission = 0
        for i, attempt in enumerate(attempts):
            since_admission += 1
            assert since_admission <= 128 and i < 250_000 and len(admitted) < 200
            assert attempt["seed"] == CCR07_BASES[topology] + 500_000 + 2 * i + int(n == 5)
            assert type(attempt["admitted"]) is bool
            if attempt["admitted"]:
                admitted.append(attempt["seed"])
                since_admission = 0
            else:
                assert attempt["rejection_reason"].strip()
        assert len(admitted) == 200 and not since_admission
        episodes = cell["episodes"]
        assert [row["seed"] for row in episodes] == admitted
        assert all(row["topology"] == topology and row["n_agents"] == n for row in episodes)
        for row in episodes:
            _ccr07_audit_physical_outcome(row, primary)
        successes = sum(row["physical_success"] for row in episodes)
        collisions = sum(row["collision"] for row in episodes)
        deadlocks = sum(row["deadlock"] for row in episodes)
        timed_out = [row["seed"] for row in episodes if row["timeout"]]
        rejected = len(attempts) - len(admitted)
        assert successes >= 196 and collisions == 0 and deadlocks == 0 and len(timed_out) <= 4
        rejection_limit_fifths = 2 if (topology, n) == ("topo_5way", 5) else 1
        assert rejected * 5 <= rejection_limit_fifths * len(attempts)
        assert cell["physical_success"] == successes / 200 and cell["timeout"] == len(timed_out) / 200
        assert cell["collisions"] == collisions and cell["deadlock"] == deadlocks
        assert cell["n_admitted"] == 200 and cell["n_rejected"] == rejected
        assert cell["rejection_rate"] == rejected / len(attempts)
        finishes = [row["finish_time"] for row in episodes if row["physical_success"]]
        assert cell["max_finish_time_s"] == max(finishes)
        if five_way:
            diagnostics = cell["short_deadline_diagnostics"]
            assert [item["seed"] for item in diagnostics] == admitted
            for item, row in zip(diagnostics, episodes, strict=True):
                completed = row["physical_success"] and row["finish_time"] <= diagnostic
                assert item["physical_success"] == completed
                if completed:
                    assert item["finish_time"] == row["finish_time"]
        else:
            diagnostics = cell["timeout_diagnostics"]
            assert [item["seed"] for item in diagnostics] == timed_out
            assert all(not item["physical_success"] or item["finish_time"] > primary for item in diagnostics)
        for item in diagnostics:
            assert item["deadline_s"] == diagnostic
            _ccr07_audit_physical_outcome(item, diagnostic)


def audit_ccr07_metrics(evaluations):
    """Recompute policy metrics from audited rows and their paired expert episodes."""
    import numpy as np

    experts = {(block["topology"], block["n_agents"]): block["episodes"] for block in evaluations
               if block["regime"] == "expert"}
    flags = ("physical_success", "admissibility_violation", "deadlock", "timeout")
    contacts = ("wall", "robot_robot", "simultaneous")
    for block in evaluations:
        if block["regime"] == "expert":
            continue
        rows = block["episodes"]
        metrics = block["metrics"]
        count = len(rows)
        assert count == metrics["episodes"] == 50
        for field in flags:
            assert all(type(row[field]) is bool for row in rows)
            np.testing.assert_allclose(metrics[field], sum(row[field] for row in rows) / count)
        successes = sum(row["physical_success"] and not row["admissibility_violation"] for row in rows)
        np.testing.assert_allclose(metrics["success_and_admissible"], successes / count)
        assert all(row["first_contact"] in (*contacts, None) for row in rows)
        for kind in contacts:
            np.testing.assert_allclose(metrics["first_contact"][kind],
                                       sum(row["first_contact"] == kind for row in rows) / count)
        assert all(type(row["veto_ticks"]) is type(row["active_ticks"]) is int
                   and 0 <= row["veto_ticks"] <= row["active_ticks"] for row in rows)
        veto_ticks = sum(row["veto_ticks"] for row in rows)
        active_ticks = sum(row["active_ticks"] for row in rows)
        assert active_ticks > 0 and (block["mode"] != "passthrough" or veto_ticks == 0)
        assert metrics["veto_ticks"] == veto_ticks and metrics["active_ticks"] == active_ticks
        np.testing.assert_allclose(metrics["veto_tick_rate"], veto_ticks / active_ticks)
        np.testing.assert_allclose(metrics["veto_episode_rate"], sum(row["veto_ticks"] > 0 for row in rows) / count)
        paired = [(row, expert) for row, expert in zip(
            rows, experts[block["topology"], block["n_agents"]], strict=True,
        ) if row["physical_success"] and expert["physical_success"]]
        assert metrics["eligible_pairs"] == len(paired)
        if paired:
            assert all(row["finish_time"] > 0 and expert["finish_time"] > 0 for row, expert in paired)
            np.testing.assert_allclose(metrics["normalized_time"], np.mean([
                row["finish_time"] / expert["finish_time"] for row, expert in paired
            ]))
        else:
            assert metrics["normalized_time"] is None



CCR08_BASE = "d552f4a264a5ad46e5ad5f82eed712d02882a61a"
CCR08_AUDITED_BASE = "023321aa6185498a81c9a87060852d1903d5fd7c"
CCR08_A = "7e7ff59cfa0083ab3562b681182372a1b15ae91d"
CCR08_PREREG = "thesis/experiments/e1_topo/prereg_ccr08.md"
CCR08_PREREG_SHA256 = "752713d3da0022868e9bfbb4bd7d5cafc49a875d02ca8b1624f385f0b73114a4"
CCR08_REGISTRY = "thesis/tools/dod_registry.yaml"
CCR08_OUTPUTS = ("thesis/data/d3", "thesis/runs/e1_topo", "thesis/results/e1_topo")
CCR08_FILE_LOCKS = {
    "configs/sim.yaml": "f69423551bbdb36be7aebe3035c4b01d8e295a6078cefc7f3d60ef8a3c86df09",
    "configs/topologies.yaml": "b19d293cf4ce9ac8ac6e8cdc25fb9088a50553394b3a37135c72e9139dc3f11e",
    "sim2d/world.py": "4cceb9a11f331bd7805422c068543250b280d4ec51eac675b3130c7bd1911d1d",
    "data/d2/manifest.json": "11578673d90598c8b18c1722577cf6d9bb0453f3f9b9e9aa3551189c7951ce16",
    "data/d2/norm.json": "5f0cefaf9305a4ba6004b9bfe1113ea17d4c4e9471f04feb7f6e7be233966fcb",
    "runs/e1_v2/training.json": "1f6bc07879314ab3d6185c2def182b07feead0eff94fbb720c417ab97414185d",
    "experiments/e1_curriculum/ccr05_scenarios.json": "b6dbc8a142124795efd7247acf91be94ab1e6a9bd53691318741b82927ac8224",
    "experiments/e2_topo/prereg_ccr07.md": "048a7594bd025657670686c64ef5295fa22318cabed9b2e22dcc2336028935f5",
    "experiments/e2_topo/amendment_ccr07a.md": "ccf97f70399bf81a94bdf24b187a0556581246c491edc72077a510e2ccf6dbc3",
    "results/e0_topo/benchmark.json": "1da0949a1f7e6b7ab06eac15a91dec9fe2586d11bf8e6a405bf1679f2f38c34a",
    "results/e0_topo/summary.json": "ee0c48d1275c7bdeb7b5561dba14efcd5835586615cd1a71ee80441cca3f8615",
    "results/e1_v2/summary.json": "e2672eb2fbbd32f4651259e5b9fbc8d6830dc199046b8938a7dedb8e51606b6f",
    "results/c3_shield_sim2d/summary.json": "56b50ef1090e18e58a24cc6b1d4a54135c5bf04ebc88772fce9dbc8a723321e7",
    "results/e2_topo/summary.json": "58eff44b92eeab27db4f96b20359514456f63462b9fda20b3fdb344b840d8863",
    "results/e3/summary.json": "e1a5485090d5c4acbf727fab54373cc4137cb46b6e7f6efd24890197cfa8d6f9",
    "tools/dod_registry.yaml": "5da73761118f09a93c2c384441bf00b4979a824499d554cc88b7e7566f3b190b",
}
CCR08_TREE_LOCKS = {
    "data/d0": (22, "4e131a57edbfb28ccb6b773e7b9ed27684a9ee0f52dd81d87709adabc9b640d4"),
    "data/d1": (22, "e3a13be8637be7f2318343df2a82ac5d3924852386795be8afe8323d51b4620e"),
    "data/d2": (11, "3f212e8d808dfb9263ce32bbf1e32febf5de06fdb74727bd6ccd981996447bb2"),
    "results/e0_topo": (2, "3018c0e89d9030c050b13b69b004810af44d539fe4119771ceb684afc79d8408"),
    "results/e2_topo": (6, "9f17a72312fc129515d8304331ecb760e706793a0c1e0ed8db3f4f15d8881274"),
}
CCR08_CHECKPOINT_LOCKS = {
    "all": (165, "295bd6a66345d105c1de3a5c0282529d104923da5f485e5f1333a1e250b28676"),
    "final": (15, "6efaae5821bb7e417d0497701d9df0da2b1c5fd6dbecdc4caa01e81096e5e354"),
}
CCR08_PRIOR_DOCUMENTS_SHA256 = "71730a08d838b9d0d0f4bb4357ff71e2582428e0e05e5fb242c7d1888014992d"
CCR08_PRIOR_DOCUMENTS = (
    "experiments/e1_curriculum/prereg.md",
    "experiments/e1_curriculum/prereg_ccr04.md",
    "experiments/e1_curriculum/prereg_ccr05.md",
    "experiments/e2_topo/amendment_ccr07a.md",
    "experiments/e2_topo/prereg_ccr07.md",
    "experiments/e3_distillation/prereg_ccr06.md",
)
CCR08_CORE = "workspace/src/talos_core"
CCR08_CORE_LOCK = (12, "c6ec29d23c79ae5f81e1ac2f889e9beeb5dc240dc16736ca053b9d9592a18e73")
CCR08_BINARY_SHA256 = "f2fe8a9a0230379d6d05d897a176206a69475fb272a2c59a10a617463f8bbfad"
CCR08_PUBLIC_TAGS = {
    "refs/tags/milestone-2026-12-05": "81a50a77724f6111acb71702749b39326df78a4e",
    "refs/tags/s1-main-2026-12-03": "4de179d775eed24dd21fc5eccd35d6b85fc31a51",
}
CCR08_RETIRED_TAG = "refs/tags/ubc-2026-12-15"
CCR08_TOPOLOGIES = ("topo_3way", "topo_4way", "topo_5way")
CCR08_QUOTAS = {1: 350, 2: 120, 3: 84, 4: 49, 5: 46}
CCR08_CELLS = tuple(product(CCR08_TOPOLOGIES, CCR08_QUOTAS))
CCR08_EVAL_CELLS = (*product(CCR08_TOPOLOGIES, (2, 5)), ("topo_4way", 10))
CCR08_LIMITATIONS = (
    "The five paired training seeds provide limited inferential resolution. Bootstrap intervals condition on "
    "the fixed expert-admitted scenarios and do not capture the full uncertainty from scenario sampling, "
    "admission, dataset collection or topology selection. Ten thousand bootstrap replicates improve numerical "
    "stability without increasing the number of independent training seeds.",
    "D3 contains all three evaluated topologies. The experiment assesses generalization to unseen scenarios "
    "within those topologies. It cannot establish zero-shot transfer to an unseen topology.",
    "The 3-way and 4-way evaluations use primary deadlines of 48 and 75 seconds for two and five agents. "
    "The 5-way evaluation uses 60 and 105 seconds. Geometry, maneuver distributions, deadline budgets and "
    "admission probabilities differ across topologies.",
    "Successful DART collection conditions the training distribution on recoverable expert trajectories. "
    "Admission and rejection statistics must accompany all performance claims.",
    "The historical E1-v2 comparison changes training data, normalization and potentially optimization budget. "
    "It is a descriptive comparison of training pipelines. The matched E1-topo triplets isolate the effect of "
    "Phase-1 topology ordering under the specified schedule.",
)


def _require_ccr08(condition, message):
    if not condition:
        raise ValueError(f"CCR-08: {message}")


def _added_lines(path, *refs):
    patch = git("diff", "--no-ext-diff", "--no-textconv", "--unified=0", *refs, "--", str(path))
    return [line[1:] for line in patch.decode().splitlines() if line.startswith("+") and not line.startswith("+++")]


def _ccr08_registry_prefix(active):
    snapshot = git("show", f"{CCR08_BASE}:{CCR08_REGISTRY}")
    expected = CCR08_FILE_LOCKS["tools/dod_registry.yaml"]
    _require_ccr08(sha256(snapshot).hexdigest() == expected and active.startswith(snapshot),
                   "the active registry must preserve the locked 43-ticket byte prefix.")
    _check_registry_ids(snapshot, CCR07_IDS)
    return snapshot


def _ccr08_check_prereg_text(source):
    text = source.decode("utf-8")
    revisions = re.findall(r"^## (R[0-9]+) — ", text, re.MULTILINE)
    gates = re.findall(r"^- .(G[0-9]+) — ", text, re.MULTILINE)
    _require_ccr08(revisions == [f"R{n}" for n in range(1, 13)] and gates == [f"G{n}" for n in range(10)],
                   "the preregistration must define R1–R12 and G0–G9 in order.")
    coordinators = re.findall(r"Prof\. dr\. [^*\n]+", text)
    _require_ccr08(coordinators == ["Prof. dr. Radu Tudor Ionescu"],
                   "the preregistration must name the sole thesis coordinator.")
    _require_ccr08(all(paragraph in text.split("\n\n") for paragraph in CCR08_LIMITATIONS),
                   "the preregistration must preserve the five verbatim limitation paragraphs.")


def _ccr08_check_english(paths, *, base=CCR08_BASE, require=_require_ccr08):
    """Scan added prose and docstrings without inspecting the historical registry prefix."""
    for name in paths:
        path = _ccr07_safe_path(REPO, name)
        if not path.is_file() or path.suffix not in (".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".txt"):
            continue
        if path.suffix == ".py":
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            diff = git("diff", "--no-ext-diff", "--no-textconv", "--unified=0", base, "--", name).decode()
            changed = set()
            for start, count in re.findall(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE):
                changed.update(range(int(start), int(start) + int(count or 1)))
            if name == "thesis/tools/dod.py":
                for node in tree.body:
                    if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                            and target.id == "_NON_ENGLISH_MARKERS" for target in node.targets):
                        changed.difference_update(range(node.lineno, node.end_lineno + 1))
            lines = source.splitlines()
            additions = [lines[number - 1] for number in sorted(changed)]
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                docstring = ast.get_docstring(node, clean=False)
                if docstring is not None:
                    expression = node.body[0]
                    if any(line in changed for line in range(expression.lineno, expression.end_lineno + 1)):
                        additions.append(docstring)
        else:
            additions = _added_lines(name, base)
        require(not _NON_ENGLISH_MARKERS.search("\n".join(additions)), f"English prose required in {name}.")


def _ccr08_ancestry(run):
    head = git("rev-parse", "HEAD").decode().strip()
    _require_ccr08(git("symbolic-ref", "--short", "HEAD").strip() == b"c3/ccr08-d3",
                   "official CCR-08 work requires branch c3/ccr08-d3.")
    _require_ccr08(git("merge-base", "main", head).decode().strip() == CCR08_BASE,
                   "the branch must retain its frozen merge base with main.")
    _require_ccr08(git("rev-list", "--parents", "-n", "1", CCR08_A).decode().split() == [CCR08_A, CCR08_BASE]
                   and changed_files(CCR08_A, CCR08_BASE) == [CCR08_PREREG],
                   "Commit A must isolate the preregistration on the sanitized base.")
    descendants = git("rev-list", "--first-parent", "--reverse", f"{CCR08_A}..{head}").decode().split()
    _require_ccr08(bool(descendants), "the preregistration must precede execution.")
    setup = descendants[0]
    _require_ccr08(git("rev-list", "--parents", "-n", "1", setup).decode().split() == [setup, CCR08_A]
                   and set(changed_files(setup, CCR08_A)) == {CCR08_REGISTRY, "thesis/tools/dod.py"},
                   "Commit B must have only Commit A as parent and change only the DoD tools.")
    execution = head if run is None else run.get("execution_commit")
    _require_ccr08(isinstance(execution, str) and re.fullmatch(r"[a-f0-9]{40}", execution) is not None
                   and git("rev-parse", "--verify", f"{execution}^{{commit}}").decode().strip() == execution
                   and git("merge-base", setup, execution).decode().strip() == setup
                   and git("merge-base", execution, head).decode().strip() == execution,
                   "execution must satisfy A < execution_commit <= HEAD and include Commit B.")
    return head, setup, execution


def _ccr08_check_outputs(setup, require_empty):
    commits = git("log", "--all", "--full-history", "--format=%H", "--", *CCR08_OUTPUTS).decode().split()
    for commit in commits:
        _require_ccr08(not require_empty and commit != setup
                       and git("merge-base", setup, commit).decode().strip() == setup,
                       f"found a preexisting official output in Git at {commit}.")
    if require_empty:
        _require_ccr08(not git("ls-files", "-z", "--", *CCR08_OUTPUTS), "official outputs exist in the index.")
    for name in CCR08_OUTPUTS:
        path = _ccr07_safe_path(REPO, name)
        _require_ccr08(not path.exists() or (not require_empty and path.is_dir()
                       and not any(child.is_symlink() for child in path.rglob("*"))),
                       f"occupied or unsafe official destination {name}.")


def _ccr08_collection(root, paths, lock, name):
    count, expected = lock
    records = {path.relative_to(root).as_posix(): _ccr07_file_hash(
        _ccr07_safe_path(root, path.relative_to(root))
    ) for path in paths}
    _require_ccr08(len(records) == len(paths) == count and _ccr07_collection_sha256(records) == expected,
                   f"collection count or SHA-256 mismatch for {name}.")


def _ccr08_frozen_inputs(execution):
    """Verify on-disk artifacts, tracked content, public tags and the compiled extension."""
    import talos_py

    tracked = set(os.fsdecode(path) for path in git("ls-tree", "-r", "--name-only", "-z", CCR08_BASE).split(b"\0"))
    for name, expected in CCR08_FILE_LOCKS.items():
        relative = f"thesis/{name}"
        locked = git("show", f"{CCR08_BASE}:{relative}") if relative in tracked else None
        if name == "tools/dod_registry.yaml":
            actual = _ccr08_registry_prefix(REGISTRY.read_bytes())
        else:
            actual = _ccr07_safe_path(REPO, relative).read_bytes()
        _require_ccr08(sha256(actual).hexdigest() == expected, f"SHA-256 mismatch for {relative}.")
        if locked is not None:
            _require_ccr08(actual == locked == git("show", f"{CCR08_AUDITED_BASE}:{relative}"),
                           f"audited and sanitized contents differ for {relative}.")

    for name, lock in CCR08_TREE_LOCKS.items():
        directory = _ccr07_safe_path(THESIS, name)
        files = _ccr07_inventory(directory)
        _ccr08_collection(THESIS, [directory / path for path in files], lock, name)

    run = _ccr07_safe_path(THESIS, "runs/e1_v2")
    training = json.loads((run / "training.json").read_bytes())["runs"]
    _ccr08_collection(THESIS, list(run.rglob("*.pt")), CCR08_CHECKPOINT_LOCKS["all"], "all E1-v2 checkpoints")
    _ccr08_collection(THESIS, [run / row["checkpoint_paths"]["3603"] for row in training],
                      CCR08_CHECKPOINT_LOCKS["final"], "final E1-v2 checkpoints")
    _ccr08_collection(THESIS, [THESIS / name for name in CCR08_PRIOR_DOCUMENTS],
                      (6, CCR08_PRIOR_DOCUMENTS_SHA256), "prior preregistrations and amendments")
    core = _ccr07_safe_path(REPO, CCR08_CORE)
    _ccr08_collection(REPO, [core / path for path in _ccr07_inventory(core)], CCR08_CORE_LOCK, CCR08_CORE)

    scientific = [f"thesis/{name}" for name in (*CCR08_FILE_LOCKS, *CCR08_TREE_LOCKS, *CCR08_PRIOR_DOCUMENTS)
                  if f"thesis/{name}" != CCR08_REGISTRY]
    scientific.extend((CCR08_CORE, "thesis/runs/e1_v2"))
    _require_ccr08(not git("diff", "--name-only", CCR08_AUDITED_BASE, CCR08_BASE, "--", *scientific),
                   "tracked scientific files differ between the audited and sanitized base.")
    protected = (*scientific, "iclp", "sa_labs")
    for refs in ((CCR08_BASE, execution), (CCR08_BASE, "HEAD"), ("--cached", CCR08_BASE), (CCR08_BASE,)):
        _require_ccr08(not git("diff", "--no-ext-diff", "--name-only", *refs, "--", *protected),
                       "protected tracked files differ from the sanitized base.")

    for ref, expected in CCR08_PUBLIC_TAGS.items():
        _require_ccr08(git("rev-parse", "--verify", ref).decode().strip() == expected, f"tag object mismatch for {ref}.")
    retired_refs = git("for-each-ref", "--format=%(refname)", CCR08_RETIRED_TAG).decode().splitlines()
    _require_ccr08(CCR08_RETIRED_TAG not in retired_refs,
                   "the tag retired during public sanitization must remain absent.")
    _require_ccr08(git("merge-base", CCR05_BASE, CCR08_BASE).decode().strip() == CCR05_BASE,
                   "the historical C2 commit must be an ancestor of the sanitized base.")
    binary = Path(talos_py.__file__).resolve()
    _require_ccr08(any(binary.name.endswith(suffix) for suffix in EXTENSION_SUFFIXES)
                   and _ccr07_file_hash(binary) == CCR08_BINARY_SHA256, "compiled talos_py extension SHA-256 mismatch.")


def _ccr08_seed_digest(seeds):
    return sha256(json.dumps(seeds, separators=(",", ":")).encode("utf-8")).hexdigest()


def _ccr08_frozen_lots():
    benchmark = (REPO / CCR07_BENCHMARK).read_bytes()
    lots = _ccr07_ordered_lots(benchmark)
    four_way = json.loads((REPO / CCR05_INPUT).read_bytes())["lists"]
    _require_ccr08(len(four_way) == 3, "expected three frozen 4-way lots.")
    for lot in four_way:
        n, seeds = lot["N"], lot["seeds"]
        key = ("topo_4way", n)
        _require_ccr08(key in CCR08_EVAL_CELLS and key not in lots and len(seeds) == (80 if n == 10 else 50)
                       and lot["split"] == ("heldout_n10" if n == 10 else "rollout_eval")
                       and _ccr08_seed_digest(seeds) == lot["seeds_sha256"], "invalid frozen 4-way seed inventory.")
        lots[key] = seeds
    combined = [seed for lot in lots.values() for seed in lot]
    _require_ccr08(all(type(seed) is int for seed in combined) and len(combined) == len(set(combined)) == 380,
                   "expected 380 distinct integer scenario IDs.")
    return lots


def check_ccr08_prereg(*, require_empty=True, run=None):
    """Verify CCR-08 and return expected execution provenance and ordered frozen lots."""
    head, setup, execution = _ccr08_ancestry(run)
    prereg = _ccr07_safe_path(REPO, CCR08_PREREG).read_bytes()
    _require_ccr08(sha256(prereg).hexdigest() == CCR08_PREREG_SHA256 and all(
        git("show", f"{ref}:{CCR08_PREREG}") == prereg for ref in (CCR08_A, execution, head, "")
    ), "preregistration SHA-256 or committed bytes differ from Commit A.")
    _ccr08_check_prereg_text(prereg)
    _ccr08_check_outputs(setup, require_empty)
    load_registry()
    active = REGISTRY.read_bytes()
    _require_ccr08(all(git("show", f"{ref}:{CCR08_REGISTRY}") == active for ref in (setup, execution, head, "")),
                   "the active registry must match Commit B, execution, HEAD and the index.")
    _ccr08_frozen_inputs(execution)
    _ccr08_check_english(changed_files(head, CCR08_BASE))
    lots = _ccr08_frozen_lots()
    provenance = dict(
        base_commit=CCR08_BASE, prereg_commit=CCR08_A, prereg_sha256=CCR08_PREREG_SHA256,
        execution_commit=execution, registry_commit=setup, talos_py_binary_sha256=CCR08_BINARY_SHA256,
        scenario_seed_sha256={f"{topology}/N={n}": _ccr08_seed_digest(seeds)
                              for (topology, n), seeds in sorted(lots.items())},
    )
    if run is not None:
        _require_ccr08(all(run.get(key) == value for key, value in provenance.items()),
                       "recorded execution provenance differs from the frozen inputs.")
    return provenance, lots


def check_ccr08_command_syntax():
    """Parse future shell commands and embedded Python without executing them."""
    _check_command_syntax(CCR08_IDS[1:])
    print("CCR08-02 through CCR08-04 shell and Python command syntax is valid.")


def audit_ccr08_registration():
    """Run the preregistration ticket checks on clean Commit B."""
    head, setup, _ = _ccr08_ancestry(None)
    _require_ccr08(head == setup and not git("status", "--porcelain"), "CCR08-01 must execute on clean Commit B.")
    _require_ccr08(git("rev-parse", "main").decode().strip() == CCR08_BASE, "main has moved from the frozen base.")
    check_ccr08_prereg()
    print("CCR-08 governance, preregistration, English prose, registry, frozen inputs and empty destinations verified.")
    check_ccr07_prereg(require_empty=False)
    print("CCR-07 historical registry and preregistration verified.")
    check_ccr08_command_syntax()



def _ccr08_json(root, name):
    return json.loads(_ccr07_safe_path(root, name).read_bytes())


def _ccr08_jsonl(root, name):
    return [json.loads(line) for line in _ccr07_safe_path(root, name).read_bytes().splitlines()]


def _ccr08_g0(provenance):
    _, setup, _ = _ccr08_ancestry(provenance)
    commits = git("rev-list", "--first-parent", "--reverse", f"{setup}..{provenance['execution_commit']}")
    descendants = commits.decode().split()
    _require_ccr08(bool(descendants), "record the CCR08-01 PASS before official work.")
    receipt = descendants[0]
    log_path = LOG.relative_to(REPO).as_posix()
    _require_ccr08(git("rev-list", "--parents", "-n", "1", receipt).decode().split() == [receipt, setup]
                   and changed_files(receipt, setup) == [log_path], "Commit C must isolate the CCR08-01 receipt.")
    before = git("show", f"{setup}:{log_path}")
    after = git("show", f"{receipt}:{log_path}")
    added = after[len(before):].splitlines()
    _require_ccr08(after.startswith(before) and len(added) == 1, "Commit C must append one DoD record.")
    row = json.loads(added[0])
    _require_ccr08(row["ticket_id"] == "CCR08-01" and row["git_head"] == setup and row["pass"] is True
                   and not row["errors"] and set(row["checked_files"]) == {CCR08_REGISTRY, "thesis/tools/dod.py"}
                   and row["command_results"] == [{"command": command, "returncode": 0}
                                                   for command in load_registry()["CCR08-01"]["commands"]],
                   "the clean Commit B CCR08-01 PASS is required before official work.")


def _ccr08_deadline(topology, n):
    return 30 + (15 if topology == "topo_5way" else 9) * n


def check_ccr08_collection_ready():
    """Verify G0–G3 before the first official collection write."""
    provenance, _ = check_ccr08_prereg()
    _ccr08_g0(provenance)
    audit_ccr07_e0(_ccr08_json(THESIS, "results/e0_topo/summary.json"))
    subprocess.run(
        ["uv", "run", "python", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "tests/sim2d/test_d3_topology.py", "tests/ml/test_d3_dataset.py"],
        cwd=THESIS, check=True,
    )
    return provenance


def _ccr08_historical_ids():
    seeds = set()
    for name in ("d0", "d1", "d2"):
        seeds.update(row["ep_id"] for row in _ccr08_jsonl(THESIS, f"data/{name}/episodes.jsonl"))
    seeds.update(row["ep_id"] for row in _ccr08_jsonl(THESIS, "data/d2/attempts.jsonl"))
    for lot in _ccr08_json(REPO, CCR05_INPUT)["lists"]:
        seeds.update(lot["seeds"])
    for filename, key in (("benchmark.json", "lots"), ("summary.json", "cells")):
        for cell in _ccr08_json(THESIS, f"results/e0_topo/{filename}")[key]:
            seeds.update(row["seed"] for row in cell["attempts"])
    return seeds


def _ccr08_audit_attempts(attempts, bases):
    from collections import Counter

    historical = _ccr08_historical_ids()
    seen = set()
    accepted = {}
    counts = {key: Counter() for key in CCR08_CELLS}
    for row in attempts:
        topology, n = key = row["topology"], row["N"]
        _require_ccr08(key in counts and type(n) is int, f"invalid collection cell {key}.")
        counter = counts[key]
        i = counter["candidates"]
        seed = bases[topology] + 5 * i + n - 1
        _require_ccr08(i < 200_000 and type(row["ep_id"]) is int and row["ep_id"] == row["seed"] == seed
                       and seed not in historical and seed not in seen,
                       f"invalid, repeated or historical candidate ID {seed}.")
        seen.add(seed)
        counter["candidates"] += 1
        counter["since_acceptance"] += 1
        quota = CCR08_QUOTAS[n]
        _require_ccr08(counter["candidates"] <= 3 * quota and counter["since_acceptance"] <= 128
                       and counter["accepted"] < quota, f"candidate limit exceeded in {key}.")
        deadline = _ccr08_deadline(*key)
        nominal, dart = row["nominal"], row["dart"]
        _ccr07_audit_physical_outcome(nominal, deadline)
        _require_ccr08(type(nominal["admitted"]) is bool, f"missing nominal admission for {seed}.")
        counter["nominal_inadmissible"] += not nominal["admitted"]
        eligible = nominal["admitted"] and nominal["physical_success"]
        _require_ccr08((dart is not None) == eligible, f"incorrect DART eligibility for {seed}.")
        if dart is not None:
            _ccr07_audit_physical_outcome(dart, deadline)
            _require_ccr08(type(dart["admitted"]) is bool
                           and re.fullmatch(r"[a-f0-9]{64}", nominal["initial_state_sha256"]) is not None
                           and dart["initial_state_sha256"] == nominal["initial_state_sha256"],
                           f"DART admission or replay initial state mismatch for {seed}.")
            counter["dart_collections"] += 1
        keep = eligible and dart["admitted"] and dart["physical_success"]
        _require_ccr08(row["accepted"] is keep and (keep or bool(row["reason"])), f"incorrect outcome for {seed}.")
        if keep:
            accepted[seed] = key
            counter["accepted"] += 1
            counter["since_acceptance"] = 0

    rates = []
    for (topology, n), counter in counts.items():
        key = (topology, n)
        kept, collections, candidates = (counter[k] for k in ("accepted", "dart_collections", "candidates"))
        _require_ccr08(kept == CCR08_QUOTAS[n] and 2 * (collections - kept) <= collections,
                       f"quota or conditional DART rejection gate failed in {key}.")
        nominal_rate = counter["nominal_inadmissible"] / candidates
        historical_ceiling = None
        if key in CCR07_CELLS:
            historical_ceiling = 0.40 if key == ("topo_5way", 5) else 0.20
        rates.append(dict(
            topology=topology, N=n, candidates=candidates, accepted=kept,
            nominal_inadmissible=counter["nominal_inadmissible"], dart_collections=collections,
            r_nominal=nominal_rate, r_DART=(collections - kept) / collections, r_total=1 - kept / candidates,
            historical_nominal_ceiling=historical_ceiling,
            exceeds_historical_nominal_ceiling=historical_ceiling is not None and nominal_rate > historical_ceiling,
        ))
    return accepted, rates


def _ccr08_audit_shards(root, shards, inventory):
    import numpy as np
    from collections import Counter
    from ml.dataset.generate import phase_for_agent
    from ml.dataset.schema import SHARD_FIELDS

    counts = Counter()
    found = set()
    first, squares = np.zeros(56, dtype=np.float64), np.zeros(56, dtype=np.float64)
    size = 0
    for name in shards:
        with np.load(_ccr07_safe_path(root, name), allow_pickle=False) as arrays:
            rows = len(arrays["tick"])
            _require_ccr08(0 < rows <= 50_000 and set(arrays.files) == SHARD_FIELDS.keys(),
                           f"invalid DATA-1 shard {name}.")
            for field, (dtype, shape) in SHARD_FIELDS.items():
                values = arrays[field]
                _require_ccr08(values.shape == (rows, *shape) and values.dtype == dtype and np.isfinite(values).all(),
                               f"invalid shape, dtype or values for {name}:{field}.")
            actions = arrays["act"]
            _require_ccr08(np.all((actions[:, 0] == 0) | (actions[:, 0] >= np.float32(0.02)))
                           and np.all(actions[:, 0] <= np.float32(0.50))
                           and np.all(np.abs(actions[:, 1]) <= np.float32(0.4614)),
                           f"clean action bounds failed in {name}.")
            ep_ids, agents, ticks = (arrays[field].tolist() for field in ("ep_id", "agent_id", "tick"))
            phase = {}
            for ep, agent, tick in zip(ep_ids, agents, ticks, strict=True):
                key = (ep, agent, tick)
                info = inventory.get(ep)
                _require_ccr08(info is not None and 0 <= agent < info["N"] and 0 <= tick and key not in found,
                               f"invalid or duplicate frame key {key}.")
                if (ep, agent) not in phase:
                    phase[ep, agent] = phase_for_agent(ep, agent)
                _require_ccr08(tick % 5 == phase[ep, agent] and tick * 0.02 >= info["start_delay"][agent],
                               f"invalid sampling phase or start-delay alignment for {key}.")
                found.add(key)
            counts.update(ep_ids)
            obs = arrays["obs56"].astype(np.float64)
            first += obs.sum(axis=0)
            squares += np.square(obs).sum(axis=0)
            size += rows

    _require_ccr08(size > 0 and counts == {ep: row["n_frames"] for ep, row in inventory.items()},
                   "shard row counts differ from the episode inventory.")
    mean = first / size
    std = np.sqrt(np.maximum(0.0, squares / size - np.square(mean)))
    std[std == 0] = 1.0
    norm = _ccr08_json(root, "norm.json")
    _require_ccr08(norm["v_max"] == 0.50 and norm["delta_max"] == 0.4614, "normalization action scales differ.")
    np.testing.assert_array_equal(norm["mean"], mean)
    np.testing.assert_array_equal(norm["std"], std)
    return size


def audit_ccr08_dataset():
    """Recompute historical feasibility and audit D3 acquisition, shards and normalization."""
    root = _ccr07_safe_path(THESIS, "data/d3")
    manifest = _ccr08_json(root, "manifest.json")
    provenance, _ = check_ccr08_prereg(require_empty=False, run=manifest["provenance"])
    _ccr08_g0(provenance)
    audit_ccr07_e0(_ccr08_json(THESIS, "results/e0_topo/summary.json"))

    config_path = _ccr07_safe_path(THESIS, "configs/dataset_d3.yaml")
    config = yaml.safe_load(config_path.read_bytes())
    config_ref = config_path.relative_to(REPO).as_posix()
    _require_ccr08(config_path.read_bytes() == git("show", f"{provenance['execution_commit']}:{config_ref}")
                   and _ccr07_file_hash(config_path) == manifest["config_sha256"],
                   "dataset config differs from the recorded execution commit or digest.")
    bases = config["seed_bases"]
    _require_ccr08(bases == dict(zip(CCR08_TOPOLOGIES, range(13_000_000, 16_000_000, 1_000_000), strict=True)),
                   "invalid D3 seed intervals.")
    _require_ccr08(manifest["dataset_id"] == "D3" and set(manifest["splits"]) == {"train"}
                   and manifest["sigma_delta_rad"] == 0.08 and manifest["window_ticks"] == 10,
                   "invalid dataset split or DART parameters.")

    files = _ccr07_inventory(root)
    del files["manifest.json"]
    _require_ccr08(files == manifest["file_sha256"], "manifest file inventory or SHA-256 mismatch.")
    shards = sorted(path for path in files if re.fullmatch(r"train/shard_\d+\.npz", path))
    _require_ccr08(shards and set(files) == {"attempts.jsonl", "episodes.jsonl", "norm.json", *shards},
                   "invalid train-only dataset layout.")
    accepted, rates = _ccr08_audit_attempts(_ccr08_jsonl(root, "attempts.jsonl"), bases)
    _require_ccr08(manifest["cell_rates"] == rates, "published rejection rates or historical flags differ.")
    episodes = _ccr08_jsonl(root, "episodes.jsonl")
    inventory = {row["ep_id"]: row for row in episodes}
    _require_ccr08(len(episodes) == len(inventory) == len(accepted) == 1_947 and inventory.keys() == accepted.keys(),
                   "episode inventory differs from the accepted collection IDs.")
    for ep, row in inventory.items():
        _require_ccr08((row["topology"], row["N"]) == accepted[ep] and row["seed"] == ep and row["split"] == "train"
                       and len(row["start_delay"]) == row["N"] and all(delay >= 0 for delay in row["start_delay"]),
                       f"invalid episode metadata for {ep}.")
    size = _ccr08_audit_shards(root, shards, inventory)
    _require_ccr08(manifest["splits"]["train"] == dict(episodes=1_947, frames=size, shards=len(shards)),
                   "manifest train split counts differ.")
    print("CCR-08 historical feasibility, D3 quotas, DART outcomes, seed isolation and dataset bytes verified.")
    return manifest, inventory, shards


def _ccr08_plans(inventory, shards):
    import numpy as np

    root = _ccr07_safe_path(THESIS, "data/d3")
    directory = _ccr07_safe_path(THESIS, "runs/e1_topo")
    ep_cells = {ep: (row["topology"], row["N"]) for ep, row in inventory.items()}
    parts = {key: [] for key in CCR08_CELLS}
    sample = {key: [] for key in CCR08_CELLS}
    offset = 0
    for name in shards:
        with np.load(_ccr07_safe_path(root, name), allow_pickle=False) as arrays:
            ep_ids = arrays["ep_id"]
            obs = arrays["obs56"]
            keys = np.empty(len(ep_ids), dtype=np.int8)
            for ep in np.unique(ep_ids):
                keys[ep_ids == ep] = CCR08_CELLS.index(ep_cells[int(ep)])
            for cell_index, key in enumerate(CCR08_CELLS):
                local = np.flatnonzero(keys == cell_index)
                parts[key].append(local + offset)
                sample[key].extend(obs[local[:32 - len(sample[key])]])
            offset += len(ep_ids)
    cells = {key: np.concatenate(rows) for key, rows in parts.items()}
    minima = {n: min(len(cells[topology, n]) // 256 for topology in CCR08_TOPOLOGIES) for n in CCR08_QUOTAS}
    _require_ccr08(all(value > 0 for value in minima.values()), "every fleet size must contribute a complete batch.")
    k = sum(minima.values())
    length, updates = 3 * k, 9 * k
    counts = [dict(topology=topology, N=n, retained=len(cells[topology, n]),
                   omitted=len(cells[topology, n]) - 256 * minima[n]) for topology, n in CCR08_CELLS]
    plan_index = _ccr08_json(directory, "plans.json")
    provenance, _ = check_ccr08_prereg(require_empty=False, run=plan_index["provenance"])
    _ccr08_g0(provenance)
    expected_budget = dict(K=k, L=length, U=updates, m_N={str(n): m for n, m in minima.items()}, cells=counts)
    _require_ccr08(all(plan_index.get(key) == value for key, value in expected_budget.items())
                   and plan_index["dataset_manifest_sha256"] == _ccr07_file_hash(root / "manifest.json"),
                   "published training budget differs from frozen D3.")
    plans = {}
    for seed, name in enumerate(plan_index["plans"]):
        rng = np.random.Generator(np.random.PCG64(seed))
        blocks = []
        for topology in CCR08_TOPOLOGIES:
            selections = []
            for n, m in minima.items():
                indices = cells[topology, n].copy()
                rng.shuffle(indices)
                selections.append(indices[:256 * m])
            pool = np.concatenate(selections)
            rng.shuffle(pool)
            blocks.append(pool.reshape(k, 256))
        phase1 = np.concatenate(blocks)
        common = phase1[rng.permutation(length)]
        uniform = phase1[rng.permutation(length)]
        anti = np.concatenate(blocks[::-1])
        with np.load(_ccr07_safe_path(directory, name), allow_pickle=False) as saved:
            _require_ccr08(set(saved.files) == set(CCR07_REGIMES), f"invalid regime inventory in plan {seed}.")
            for regime, first in zip(CCR07_REGIMES, (phase1, uniform, anti), strict=True):
                expected = np.concatenate((first, common, common))
                np.testing.assert_array_equal(saved[regime], expected)
                _require_ccr08(saved[regime].dtype == np.dtype("int64"), "plan indices must be int64.")
                plans[regime, seed] = expected

    _require_ccr08(plans.keys() == set(product(CCR07_REGIMES, range(5)))
                   and len(set(plan_index["plans"])) == 5, "expected five distinct triplet plans.")
    canonical = np.asarray([frame for key in CCR08_CELLS for frame in sample[key]], dtype=np.float32)
    _require_ccr08(canonical.shape == (480, 56), "expected 32 canonical ONNX inputs per cell.")
    return length, updates, plans, canonical, provenance


def _ccr08_batch_digests(indices, length):
    data = indices.astype("<i8", copy=False)
    rows = (row.tobytes() for row in data)
    return dict(batch_sequence_hash=sha256(data.tobytes()).hexdigest(),
                batch_multiset_hash=sha256(b"".join(sorted(rows))).hexdigest(),
                phase2_sequence_hash=sha256(data[length:].tobytes()).hexdigest())


def check_ccr08_training_ready():
    """Verify D3 and the five published triplet plans before training."""
    manifest, inventory, shards = audit_ccr08_dataset()
    plans = _ccr08_plans(inventory, shards)
    _require_ccr08(git("merge-base", manifest["provenance"]["execution_commit"], plans[-1]["execution_commit"])
                   .decode().strip() == manifest["provenance"]["execution_commit"],
                   "the D3 collection must precede or share the plan execution commit.")
    return plans


def _ccr08_onnx_parity(path, checkpoint, norm, canonical):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from ml.models.policy import PolicyNet, RawObsPolicy

    model = PolicyNet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    policy = RawObsPolicy(model, norm, (3,)).eval()
    _require_ccr08(sum(parameter.numel() for parameter in model.parameters()) == 15_682,
                   "the checkpoint does not use MODEL-1.")
    graph = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(graph, full_check=True)
    opsets = [item.version for item in graph.opset_import if item.domain in ("", "ai.onnx")]
    _require_ccr08(opsets == [17] and len(graph.graph.input) == len(graph.graph.output) == 1
                   and all(value.type.tensor_type.shape.dim[0].dim_param
                           for value in (*graph.graph.input, *graph.graph.output)),
                   "ONNX export requires opset 17 and a dynamic batch interface.")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def infer(rows):
        result, = session.run(None, {input_name: rows})
        _require_ccr08(result.shape == (len(rows), 2) and np.isfinite(result).all(),
                       "ONNX output is nonfinite or has an invalid shape.")
        return result

    with torch.inference_mode():
        expected = policy(torch.from_numpy(canonical)).numpy()
    actual = infer(canonical)
    individual = np.concatenate([infer(row[None, :]) for row in canonical])
    _require_ccr08(np.isfinite(expected).all() and max(np.max(np.abs(actual - expected)),
                   np.max(np.abs(individual - expected))) <= 1e-5, "ONNX and PyTorch parity failed.")
    perturbed = canonical.copy()
    perturbed[:, 3] += norm["std"][3]
    np.testing.assert_array_equal(infer(perturbed), actual)
    np.testing.assert_array_equal(np.concatenate([infer(row[None, :]) for row in perturbed]), individual)
    perturbed = canonical.copy()
    perturbed[:, 0] += norm["std"][0]
    perturbed_single = np.concatenate([infer(row[None, :]) for row in perturbed])
    _require_ccr08(np.max(np.abs(infer(perturbed) - actual)) > 1e-5
                   and np.max(np.abs(perturbed_single - individual)) > 1e-5, "ONNX obs56[0] must remain active.")


def audit_ccr08_training():
    """Rebuild the five plans and audit consumed indices, all checkpoints and 30 exports."""
    import numpy as np
    import torch
    from ml.models.policy import PolicyNet

    length, updates, plans, canonical, plan_provenance = check_ccr08_training_ready()
    data = _ccr07_safe_path(THESIS, "data/d3")
    directory = _ccr07_safe_path(THESIS, "runs/e1_topo")
    norm = _ccr08_json(data, "norm.json")
    training = _ccr08_json(directory, "training.json")
    provenance, _ = check_ccr08_prereg(require_empty=False, run=training["provenance"])
    _ccr08_g0(provenance)
    plan_commit = plan_provenance["execution_commit"]
    trained_at = provenance["execution_commit"]
    plans_name = "thesis/runs/e1_topo/plans.json"
    _require_ccr08(plan_commit != trained_at
                   and git("merge-base", plan_commit, trained_at).decode().strip() == plan_commit
                   and git("show", f"{trained_at}:{plans_name}") == (directory / "plans.json").read_bytes(),
                   "publish the audited numerical plan before the training execution commit.")
    expected_config = dict(model="PolicyNet", device="cpu", dtype="float32", torch_threads=1,
                           deterministic=True, batch_size=256, loss="MSE", optimizer="AdamW",
                           learning_rate=1e-3, weight_decay=1e-4, lr_schedule=None, early_stopping=False,
                           continuous_optimizer=True, masked_obs_indices=[3], obs_transform_version="zscore-mask-v1",
                           L=length, U=updates, dataset_manifest_sha256=_ccr07_file_hash(data / "manifest.json"),
                           plans_sha256=_ccr07_file_hash(directory / "plans.json"),
                           norm_sha256=_ccr07_file_hash(data / "norm.json"))
    _require_ccr08(all(training.get(key) == value for key, value in expected_config.items()),
                   "training configuration or input digests differ from the preregistration.")
    rows = {(row["regime"], row["seed"]): row for row in training["runs"]}
    _require_ccr08(rows.keys() == plans.keys() and len(training["runs"]) == 15, "expected 15 training runs.")
    schedule = {length, *(round(step * updates / 10) for step in range(1, 11))}
    initial = {}
    checkpoint_digests = {}
    exports = set()
    for (regime, seed), plan in plans.items():
        row = rows[regime, seed]
        _require_ccr08(row["init_seed"] == row["batch_seed"] == seed,
                       f"training seeds differ for {regime}/{seed}.")
        if seed not in initial:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                weights = PolicyNet().state_dict()
            initial[seed] = sha256(b"".join(value.numpy().astype("<f4").tobytes() for value in weights.values())).hexdigest()
        _require_ccr08(row["initial_weights_sha256"] == initial[seed], f"initial weights differ for {regime}/{seed}.")
        consumed = np.load(_ccr07_safe_path(directory, row["consumed_indices"]), allow_pickle=False)
        _require_ccr08(consumed.dtype == np.dtype("int64"), "consumed frame indices must be int64.")
        np.testing.assert_array_equal(consumed, plan)
        _require_ccr08(all(row.get(name) == value for name, value in _ccr08_batch_digests(consumed, length).items()),
                       f"consumption SHA-256 mismatch for {regime}/{seed}.")
        _require_ccr08(set(row["checkpoints"]) == {str(u) for u in schedule}
                       and set(row["exports"]) == {str(length), str(updates)},
                       f"invalid checkpoint or export coverage for {regime}/{seed}.")

        for update in sorted(schedule):
            record = row["checkpoints"][str(update)]
            path = _ccr07_safe_path(directory, record["path"])
            digest = _ccr07_file_hash(path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            _require_ccr08(digest == record["sha256"]
                           and (checkpoint["regime"], checkpoint["seed"], checkpoint["update"]) == (regime, seed, update)
                           and checkpoint["norm"] == norm and checkpoint["masked_obs_indices"] == (3,)
                           and checkpoint["obs_transform_version"] == "zscore-mask-v1",
                           f"checkpoint metadata or hash mismatch for {regime}/{seed}/{update}.")
            if update not in (length, updates):
                continue
            export = row["exports"][str(update)]
            model_path = _ccr07_safe_path(directory, export["path"])
            sidecar = _ccr08_json(directory, export["sidecar"])
            check_ccr08_prereg(require_empty=False, run=sidecar["provenance"])
            _require_ccr08(git("merge-base", trained_at, sidecar["provenance"]["execution_commit"]).decode().strip()
                           == trained_at and sidecar["onnx_sha256"] == _ccr07_file_hash(model_path)
                           and sidecar["checkpoint_sha256"] == digest and sidecar["norm_sha256"] == expected_config["norm_sha256"]
                           and (sidecar["regime"], sidecar["seed"], sidecar["update"]) == (regime, seed, update)
                           and sidecar["masked_obs_indices"] == [3]
                           and sidecar["obs_transform_version"] == "zscore-mask-v1" and model_path not in exports,
                           f"invalid export sidecar for {regime}/{seed}/{update}.")
            exports.add(model_path)
            _ccr08_onnx_parity(model_path, checkpoint, norm, canonical)
            checkpoint_digests[regime, seed, update] = digest
    _require_ccr08(len(exports) == 30 and exports == set(directory.rglob("*.onnx")),
                   "expected exactly 30 audited ONNX exports.")
    print("CCR-08 plans, 15 consumed training schedules, checkpoints and 30 ONNX exports verified.")
    return length, updates, checkpoint_digests, expected_config["norm_sha256"]



def _ccr08_metrics(rows, experts, mode):
    import numpy as np

    flags = ("physical_success", "admissibility_violation", "deadlock", "timeout")
    count = len(rows)
    _require_ccr08(all(type(row[name]) is bool for row in rows for name in flags)
                   and all(type(row["veto_ticks"]) is type(row["active_ticks"]) is int
                           and 0 <= row["veto_ticks"] <= row["active_ticks"] for row in rows),
                   "invalid evaluation outcome flags or post-start active ticks.")
    veto = sum(row["veto_ticks"] for row in rows)
    ticks = sum(row["active_ticks"] for row in rows)
    _require_ccr08(mode != "passthrough" or veto == 0, "passthrough recorded a veto.")
    paired = [row["finish_time"] / expert["finish_time"] for row, expert in zip(rows, experts, strict=True)
              if row["physical_success"] and expert["physical_success"]]
    return dict(
        episodes=count, **{flag: sum(row[flag] for row in rows) / count for flag in flags},
        success_and_admissible=sum(row["physical_success"] and not row["admissibility_violation"]
                                   for row in rows) / count,
        first_contact={kind: sum(row["first_contact"] == kind for row in rows) / count
                       for kind in ("wall", "robot_robot", "simultaneous")},
        veto_ticks=veto, active_ticks=ticks, veto_tick_rate=veto / ticks if ticks else 0.0,
        veto_episode_rate=sum(row["veto_ticks"] > 0 for row in rows) / count,
        eligible_pairs=len(paired), normalized_time=float(np.mean(paired)) if paired else None,
    )


def _ccr08_check_metrics(published, expected):
    import numpy as np

    _require_ccr08(published.keys() == expected.keys(), "metric keys differ from the audited set.")
    for name, value in expected.items():
        recorded = published[name]
        if isinstance(value, dict):
            _ccr08_check_metrics(recorded, value)
        elif type(value) is float:
            _require_ccr08(type(recorded) in (float, int), f"non-numeric metric {name}.")
            np.testing.assert_allclose(recorded, value, rtol=0, atol=1e-12, err_msg=name)
        else:
            _require_ccr08(type(recorded) is type(value) and recorded == value, f"invalid metric {name}.")


def _ccr08_experts(lots):
    tree = _ccr08_json(REPO, CCR07_BENCHMARK)
    experts = {(lot["topology"], lot["n_agents"]): lot["episodes"] for lot in tree["lots"]}
    for block in _ccr08_json(THESIS, "results/e1_v2/summary.json")["evaluations"]:
        if block["regime"] == "expert":
            for n in (2, 5, 10):
                selected = [row for row in block["episodes"] if row["n_agents"] == n]
                if selected:
                    experts["topo_4way", n] = selected
    _require_ccr08(experts.keys() == lots.keys(), "incomplete frozen expert references.")
    for key, rows in experts.items():
        _require_ccr08([row["seed"] for row in rows] == lots[key], f"frozen expert order differs for {key}.")
    return experts


def _ccr08_evaluation_blocks(summary, lots, checkpoints, norm_digest, updates):
    blocks = {}
    experts = _ccr08_experts(lots)
    expected = {(topology, n, update, mode, regime, seed)
                for (topology, n), (regime, seed, update), mode in product(lots, checkpoints, CCR07_MODES)
                if n != 10 or update == updates}
    for block in summary["evaluations"]:
        topology, n, update, mode, regime, seed = key = tuple(
            block[name] for name in ("topology", "n_agents", "update", "mode", "regime", "policy_seed")
        )
        _require_ccr08(key in expected and key not in blocks and type(seed) is type(n) is type(update) is int,
                       f"invalid or duplicate policy block {key}.")
        fields = dict(checkpoint_sha256=checkpoints[regime, seed, update], norm_sha256=norm_digest,
                      masked_obs_indices=[3], obs_transform_version="zscore-mask-v1", eval_mode=True,
                      gradients_enabled=False, training_updates=0, dart_noise=0, readmission_attempts=0,
                      exclusions=0, reordered=0)
        _require_ccr08(all(block.get(name) == value for name, value in fields.items()), f"invalid provenance for {key}.")
        rows = block["episodes"]
        _require_ccr08([row["seed"] for row in rows] == lots[topology, n]
                       and all(row["topology"] == topology and row["n_agents"] == n for row in rows),
                       f"scenario IDs or order differ for {key}.")
        deadline = _ccr08_deadline(topology, n)
        for row in rows:
            _ccr07_audit_physical_outcome(row, deadline)
            if topology == "topo_5way":
                short = row["short_deadline"]
                time = 30 + 9 * n
                _ccr07_audit_physical_outcome(short, time)
                completed = row["physical_success"] and row["finish_time"] <= time
                _require_ccr08(short["deadline_s"] == time and short["physical_success"] is completed
                               and (not completed or short["finish_time"] == row["finish_time"]),
                               f"invalid 5-way short-deadline diagnostic for {key}.")
        metrics = _ccr08_metrics(rows, experts[topology, n], mode)
        _ccr08_check_metrics(block["metrics"], metrics)
        if topology == "topo_5way":
            _ccr08_check_metrics(block["short_deadline_metrics"], _ccr08_short_metrics(rows))
        blocks[key] = rows
    _require_ccr08(blocks.keys() == expected and len(blocks) == 390
                   and sum(map(len, blocks.values())) == 20_400, "incomplete 390-block or 20,400-episode matrix.")

    pooled = {(b["topology"], b["n_agents"], b["update"], b["mode"], b["regime"]): b for b in summary["pooled"]}
    keys = {key[:-1] for key in expected}
    _require_ccr08(pooled.keys() == keys and len(summary["pooled"]) == len(pooled), "invalid pooled metric inventory.")
    for key in keys:
        topology, n, update, mode, _ = key
        rows = [row for seed in range(5) for row in blocks[*key, seed]]
        _ccr08_check_metrics(pooled[key]["metrics"], _ccr08_metrics(rows, experts[topology, n] * 5, mode))
        if topology == "topo_5way":
            _ccr08_check_metrics(pooled[key]["short_deadline_metrics"], _ccr08_short_metrics(rows))
    return blocks


def _ccr08_short_metrics(rows):
    flags = ("physical_success", "collision", "deadlock", "timeout")
    snapshots = [row["short_deadline"] for row in rows]
    return {name: sum(row[name] for row in snapshots) / len(snapshots) for name in flags}


def _ccr08_contrasts(summary, blocks, length, updates):
    import numpy as np

    pool = "3+4+5-way"
    expected = set(product((*CCR08_TOPOLOGIES, pool), (2, 5), (length, updates), CCR07_MODES, ("Uniform", "Anti")))
    expected.update(product(("topo_4way",), (10,), (updates,), CCR07_MODES, ("Uniform", "Anti")))
    contrasts = {(c["topology"], c["n_agents"], c["update"], c["mode"], c["comparison"]): c
                 for c in summary["contrasts"]}
    _require_ccr08(contrasts.keys() == expected and len(contrasts) == len(summary["contrasts"]) == 68,
                   "the contrast inventory must contain exactly 68 unique contrasts.")
    draws = np.random.default_rng(0).integers(0, 5, size=(10_000, 5))
    positive = {length: [], updates: []}
    for (topology, n, update, mode, comparator), row in contrasts.items():
        scope = CCR08_TOPOLOGIES if topology == pool else (topology,)
        differences = []
        for seed in range(5):
            left = [r for t in scope for r in blocks[t, n, update, mode, "Curriculum", seed]]
            right = [r for t in scope for r in blocks[t, n, update, mode, comparator, seed]]
            differences.append(100 * (sum(r["physical_success"] for r in left)
                                      - sum(r["physical_success"] for r in right)) / len(left))
        deltas = np.asarray(differences, dtype=np.float64)
        lo, hi = np.percentile(deltas[draws].mean(axis=1), [2.5, 97.5], method="linear")
        primary = topology in ("topo_5way", pool) and n == 5 and mode == "passthrough"
        verdict = "Curriculum advantage" if lo > 0 else "Curriculum disadvantage" if hi < 0 else "Inconclusive"
        _require_ccr08(row["primary"] is primary and row["verdict"] == verdict
                       and row["seed_order"] == list(range(5)), "incorrect contrast scope or verdict.")
        np.testing.assert_allclose(row["by_seed_pp"], deltas, rtol=0, atol=1e-12)
        np.testing.assert_allclose(row["mean_pp"], deltas.mean(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(row["ci95_pp"], [lo, hi], rtol=0, atol=1e-12)
        if primary:
            positive[update].append(bool(lo > 0))
    by_update = {str(update): len(flags) == 4 and all(flags) for update, flags in positive.items()}
    _require_ccr08(summary["rq1_topo"] == dict(joint_positive=all(by_update.values()), by_update=by_update),
                   "joint or checkpoint-specific RQ1-topo conclusion differs.")


def _ccr08_reference_blocks(lots):
    refs = {}
    for block in _ccr08_json(THESIS, "results/e2_topo/summary.json")["evaluations"]:
        if block["regime"] != "expert":
            key = tuple(block[field] for field in ("topology", "n_agents", "mode", "regime", "policy_seed"))
            refs[key] = block["episodes"]
    for block in _ccr08_json(THESIS, "results/e1_v2/summary.json")["evaluations"]:
        if block["update"] == 3603:
            for n in (2, 5, 10):
                rows = [row for row in block["episodes"] if row["n_agents"] == n]
                if rows:
                    refs["topo_4way", n, "passthrough", block["regime"], block["policy_seed"]] = rows
    shield = _ccr08_json(THESIS, "results/c3_shield_sim2d/summary.json")
    _require_ccr08(shield["update"] == 3603, "historical shield checkpoint differs.")
    for block in shield["evaluations"]:
        if block["mode"] == "aegis_z1_follow":
            for seed, row in block["by_seed"].items():
                refs["topo_4way", block["n_agents"], block["mode"], block["regime"], int(seed)] = row["episodes"]
    supplement = _ccr08_json(THESIS, "results/e3/summary.json")["evaluations"]
    supplement = [b for b in supplement if (b["model"], b["n_agents"], b["mode"], b["update"]) ==
                  ("BC", 2, "aegis_z1_follow", 3603)]
    _require_ccr08({b["policy_seed"] for b in supplement} == set(range(5)) and len(supplement) == 5
                   and sum(r["physical_success"] for b in supplement for r in b["episodes"]) == 247,
                   "the supplementary Uniform BC reference must be 247/250.")
    for block in supplement:
        refs["topo_4way", 2, "aegis_z1_follow", "Uniform", block["policy_seed"]] = block["episodes"]
    for (topology, n, mode, regime, seed), rows in refs.items():
        _require_ccr08([r["seed"] for r in rows] == lots[topology, n],
                       f"historical seed pairing differs for {(topology, n, mode, regime, seed)}.")
    return refs


def _ccr08_historical_comparisons(summary, blocks, lots, updates):
    refs = _ccr08_reference_blocks(lots)
    actual = {(b["topology"], b["n_agents"], b["mode"], b["regime"]): b["paired_by_seed"]
              for b in summary["historical"]}
    expected = {}
    for (topology, n), mode, regime in product(lots, CCR07_MODES, CCR07_REGIMES):
        key = (topology, n, mode, regime)
        if key == ("topo_4way", 2, "aegis_z1_follow", "Curriculum") or key == (
                "topo_4way", 2, "aegis_z1_follow", "Anti"):
            expected[key] = "N/A — no frozen reference"
            continue
        paired = []
        for seed in range(5):
            rows = blocks[topology, n, updates, mode, regime, seed]
            historical = refs[*key, seed]
            successes = sum(row["physical_success"] for row in rows)
            reference = sum(row["physical_success"] for row in historical)
            paired.append(dict(seed=seed, episodes=len(rows), physical_success=successes,
                               reference_success=reference, delta_pp=100 * (successes - reference) / len(rows)))
        expected[key] = paired
    _require_ccr08(actual == expected and len(actual) == len(summary["historical"]),
                   "matched-seed historical comparisons differ from the frozen references.")

    def curriculum(topology, n):
        return [r for seed in range(5) for r in blocks[topology, n, updates, "aegis_z1_follow", "Curriculum", seed]]

    rows5 = curriculum("topo_5way", 5)
    counts = dict(
        four_way_n5=sum(row["physical_success"] for row in curriculum("topo_4way", 5)),
        four_way_n10=sum(row["physical_success"] for row in curriculum("topo_4way", 10)),
        five_way_n5=sum(row["physical_success"] for row in rows5),
        wall_or_simultaneous=sum(row["first_contact"] in ("wall", "simultaneous") for row in rows5),
        robot_robot_or_simultaneous=sum(row["first_contact"] in ("robot_robot", "simultaneous") for row in rows5),
    )
    checks = dict(four_way_n5=counts["four_way_n5"] >= 236, four_way_n10=counts["four_way_n10"] >= 331,
                  positive_gain=counts["five_way_n5"] >= 186, recovery=counts["five_way_n5"] >= 223,
                  wall_or_simultaneous=counts["wall_or_simultaneous"] <= 5,
                  robot_robot_or_simultaneous=counts["robot_robot_or_simultaneous"] <= 5)
    _require_ccr08(summary["retention"] == dict(counts=counts, checks=checks), "retention checks differ.")


def _ccr08_report(root, summary):
    report = _ccr07_safe_path(root, "report.md").read_text(encoding="utf-8")
    prose = " ".join(line.removeprefix("> ").strip() for line in report.splitlines())
    _require_ccr08(all(paragraph in prose for paragraph in CCR08_LIMITATIONS)
                   and "N/A — no frozen reference" in report and summary["methodological_status"] == "PASS",
                   "the report must include the approved limitations and a valid methodological status.")
    renders = {ext: {p.relative_to(root).with_suffix("") for p in root.rglob(f"*{ext}")}
               for ext in (".pdf", ".png")}
    _require_ccr08(renders[".pdf"] and renders[".pdf"] == renders[".png"], "report plot renders must pair PNG and PDF.")
    for path in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", report):
        if "://" not in path:
            target = (root / path).resolve()
            _require_ccr08(target.is_relative_to(REPO) and target.is_file(), f"broken local report link {path}.")
    _ccr08_check_english(git("ls-files", "--", str(root.relative_to(REPO))).decode().splitlines())


def audit_ccr08_evaluation():
    """Verify frozen evaluation inputs, reported metrics, contrasts and descriptive checks."""
    length, updates, checkpoints, norm_digest = audit_ccr08_training()
    root = _ccr07_safe_path(THESIS, "results/e1_topo")
    summary = _ccr08_json(root, "summary.json")
    provenance, lots = check_ccr08_prereg(require_empty=False, run=summary["provenance"])
    _ccr08_g0(provenance)
    run = _ccr08_json(THESIS, "runs/e1_topo/evaluations.json")
    check_ccr08_prereg(require_empty=False, run=run["provenance"])
    _require_ccr08(git("merge-base", run["provenance"]["execution_commit"], provenance["execution_commit"])
                   .decode().strip() == run["provenance"]["execution_commit"]
                   and run["evaluations"] == summary["evaluations"],
                   "the report must reproduce the recorded ancestral evaluation.")
    blocks = _ccr08_evaluation_blocks(summary, lots, checkpoints, norm_digest, updates)
    _ccr08_contrasts(summary, blocks, length, updates)
    _ccr08_historical_comparisons(summary, blocks, lots, updates)
    _ccr08_report(root, summary)
    print("CCR-08 390 policy blocks, 20,400 episodes, 68 contrasts and historical comparisons verified.")

CCR09_BASE = "51fe8cd317a82378e2231c397764948dd1a10819"
CCR09_MAIN = "bce011eb9813d4fed7ab7e28600d8fcd067e3c76"
CCR09_CCR08_HEAD = "5228e716f06c9bd7ae095872200ad66f410e98de"
CCR09_A = "a7d79395b7d7828d822498b5e248f76cbde850f4"
CCR09_PREREG = "thesis/experiments/e4_odom_sim/prereg_ccr09.md"
CCR09_PREREG_SHA256 = "d82175074942f27e08ab76817946410b6e23d85a96d1658de358ab81e4a1e3b7"
CCR09_REGISTRY_PREFIX_SHA256 = "d6757bbdf442a7afe23eb3c43396d2f8966d77b2e5a1ff21191d6ca5338b492d"
CCR09_DOD_FILES = ("thesis/tools/dod.py", CCR08_REGISTRY)
CCR09_OUTPUTS = ("thesis/ml/odom", "thesis/runs/e4_odom_sim", "thesis/results/e4_odom_sim")
CCR09_CONFIG_LOCKS = {
    "thesis/configs/sim.yaml": "f69423551bbdb36be7aebe3035c4b01d8e295a6078cefc7f3d60ef8a3c86df09",
    "thesis/configs/robot.yaml": "17842f74ba54d18fa84b885b06f764b8553941d841613dbef4694d8a152c5162",
    "thesis/configs/lidar.yaml": "85e626af32bef6075f5f84d6a8af7bb86d0568631fd71b6559556d6898cdfef7",
    "thesis/configs/intersection.yaml": "3ac21b070d5699c5dc606861e25348331f6d9fa15f8b46544d5fc854f4492047",
}
CCR09_GATES = (
    "Governance", "Mathematical correctness", "Temporal causality", "Data isolation",
    "Plant validity", "Reference coverage", "Baseline fairness", "Training and export",
    "Evaluation integrity", "ROS integration", "Hardware readiness", "Publication",
)
CCR09_DISCLOSURES = (
    "Pre-hardware simulation disclosure. E4-SIM is a controlled synthetic experiment conducted before the "
    "acquisition of physical calibration trajectories. All motion trajectories, actuator perturbations, inertial "
    "measurements, LiDAR odometry observations, alignment scores and missing-data events used for scientific "
    "evaluation are generated in simulation. No result reported by E4-SIM constitutes evidence of physical-robot "
    "odometry accuracy.",
    "Plant-model limitation. VEH-1+ is a reduced-order synthetic vehicle and sensor model. Its actuator, drag, "
    "tire-compliance, friction, bias, noise and dropout distributions are preregistered engineering assumptions. "
    "They have not been identified from the physical vehicle. The simulated low-battery and low-friction domain "
    "represents a controlled distribution shift whose correspondence to physical operating conditions remains "
    "unverified.",
    "Reference limitation. The primary odometry metric measures agreement with a simulated, noisy LiDAR odometry "
    "reference after extrinsic compensation. The experiment does not validate a physical LiDAR scan matcher, "
    "establish ground-truth accuracy, or demonstrate that the synthetic alignment-quality model reproduces real "
    "scan-matching failures. Noise-free simulated state is retained exclusively for secondary diagnostic "
    "analysis.",
    "Generalization limitation. The comparison between Nominal, Ridge and ResidualOdomNet is conditional on the "
    "frozen simulation plant, trajectory distribution, calibration subsets, sensor assumptions and experimental "
    "protocol. Results from one nested calibration sequence do not establish generalization across arbitrary "
    "calibration collections, physical vehicles, battery states or road surfaces.",
    "Deployment limitation. ROS 2 integration, ONNX parity and measured inference latency establish software "
    "behavior only within the documented execution environment. They do not establish hard real-time guarantees, "
    "physical sensor synchronization, embedded-target performance, safe vehicle operation or successful physical "
    "deployment.",
    "Semester 2 validation requirement. Physical RQ3 validation requires independently acquired rosbag2 "
    "trajectories, verified IMU timing and axis conventions, measured sensor extrinsics, independently assessed "
    "LiDAR odometry quality, whole-trajectory data separation and a new prospective hardware evaluation protocol. "
    "The final estimator used in E5 shall be selected from hardware evidence. E4-SIM alone cannot authorize that "
    "selection.",
)


def _require_ccr09(condition, message):
    if not condition:
        raise ValueError(f"CCR-09: {message}")


def _ccr09_ancestry(run):
    head = git("rev-parse", "HEAD").decode().strip()
    _require_ccr09(git("symbolic-ref", "--short", "HEAD").strip() == b"c3/e4-odom-sim",
                   "official CCR-09 work requires branch c3/e4-odom-sim.")
    protected_refs = {
        "refs/heads/main": CCR09_MAIN,
        "refs/heads/c3/ccr08-d3": CCR09_CCR08_HEAD,
        "refs/heads/c3/ros2-d3-topo": CCR09_BASE,
    }
    for ref, expected in protected_refs.items():
        _require_ccr09(git("rev-parse", "--verify", ref).decode().strip() == expected,
                       f"protected ref moved: {ref}.")
    for commit in (CCR09_CCR08_HEAD, head):
        _require_ccr09(git("merge-base", CCR09_MAIN, commit).decode().strip() == CCR08_BASE,
                       "the protected merge base with main has changed.")
    _require_ccr09(git("rev-list", "--parents", "-n", "1", CCR09_A).decode().split() == [CCR09_A, CCR09_BASE]
                   and changed_files(CCR09_A, CCR09_BASE) == [CCR09_PREREG],
                   "Commit A must isolate the preregistration on the frozen base.")
    descendants = git("rev-list", "--first-parent", "--reverse", f"{CCR09_A}..{head}").decode().split()
    _require_ccr09(bool(descendants), "Commit B must follow Commit A.")
    setup = descendants[0]
    _require_ccr09(git("rev-list", "--parents", "-n", "1", setup).decode().split() == [setup, CCR09_A]
                   and set(changed_files(setup, CCR09_A)) == set(CCR09_DOD_FILES),
                   "Commit B must follow Commit A directly and change only the two DoD files.")
    execution = head if run is None else run.get("execution_commit")
    _require_ccr09(isinstance(execution, str) and re.fullmatch(r"[a-f0-9]{40}", execution)
                   and execution in descendants,
                   "the execution commit must be Commit B or a subsequent first-parent commit.")
    return head, setup, execution, descendants[1:]


def _ccr09_check_receipt(setup, receipt, entries):
    log_path = LOG.relative_to(REPO).as_posix()
    _require_ccr09(git("rev-list", "--parents", "-n", "1", receipt).decode().split() == [receipt, setup]
                   and changed_files(receipt, setup) == [log_path],
                   "Commit C must follow Commit B directly and change only the DoD log.")
    before = git("show", f"{setup}:{log_path}")
    after = git("show", f"{receipt}:{log_path}")
    addition = after[len(before):]
    _require_ccr09(after.startswith(before) and addition.endswith(b"\n") and addition.count(b"\n") == 1,
                   "Commit C must append exactly one newline-terminated DoD record.")
    row = json.loads(addition)
    results = [{"command": command, "returncode": 0} for command in entries["CCR09-01"]["commands"]]
    _require_ccr09(row["ticket_id"] == "CCR09-01" and row["git_head"] == setup and row["pass"] is True
                   and row["errors"] == [] and row["checked_files"] == sorted(CCR09_DOD_FILES)
                   and row["command_results"] == results,
                   "Commit C must record the passing CCR09-01 command on Commit B.")


def _ccr09_check_prereg_text(source):
    text = source.decode("utf-8")
    headings = re.findall(r"^## (R[0-9]+) — ", text, re.MULTILINE)
    gates = re.findall(r"^- \*\*(G[0-9]+) — ([^*\n]+)\*\*", text, re.MULTILINE)
    _require_ccr09(headings == [f"R{n}" for n in range(1, 13)]
                   and gates == [(f"G{n}", title) for n, title in enumerate(CCR09_GATES)],
                   "the preregistration must define R1–R12 and the named gates G0–G11 in order.")
    coordinator = "**Sole thesis coordinator:** Prof. dr. Radu Tudor Ionescu"
    _require_ccr09(coordinator in text.splitlines()
                   and re.findall(r"Prof\. dr\. [^*\n]+", text) == ["Prof. dr. Radu Tudor Ionescu"],
                   "the preregistration must name Prof. dr. Radu Tudor Ionescu as sole thesis coordinator.")
    paragraphs = text.removesuffix("\n").split("\n\n")
    _require_ccr09(all(paragraphs.count(disclosure) == 1 for disclosure in CCR09_DISCLOSURES)
                   and "`E4-SIM — synthetic pre-hardware evaluation.`" in text,
                   "the six verbatim disclosures and the table and figure label are required.")


def _ccr09_check_outputs(require_empty, receipt):
    commits = git("log", "--all", "--full-history", "--format=%H", "--", *CCR09_OUTPUTS).decode().split()
    for commit in commits:
        _require_ccr09(not require_empty and receipt is not None and commit != receipt
                       and git("merge-base", receipt, commit).decode().strip() == receipt,
                       f"official output predates registration or is outside its history: {commit}.")
    if require_empty:
        _require_ccr09(not git("ls-files", "-z", "--", *CCR09_OUTPUTS), "official outputs exist in the index.")
    for name in CCR09_OUTPUTS:
        path = _ccr07_safe_path(REPO, name)
        _require_ccr09(not path.exists() or (not require_empty and path.is_dir()
                       and not any(child.is_symlink() for child in path.rglob("*"))),
                       f"occupied or unsafe official destination {name}.")


def _ccr09_frozen_inputs(execution, require_empty):
    _ccr08_frozen_inputs(execution)
    for name, expected in CCR09_CONFIG_LOCKS.items():
        _require_ccr09(_ccr07_file_hash(_ccr07_safe_path(REPO, name)) == expected,
                       f"YAML SHA-256 mismatch for {name}.")
    _require_ccr09(_ccr07_file_hash(_ccr07_safe_path(REPO, CCR08_PREREG)) == CCR08_PREREG_SHA256,
                   "the historical CCR-08 preregistration SHA-256 has changed.")
    protected = [
        "iclp", "sa_labs", "workspace/src", "thesis/sim2d", "thesis/configs", "thesis/data",
        "thesis/experiments", "thesis/runs", "thesis/results",
        ":(exclude)thesis/experiments/e4_odom_sim", *(f":(exclude){path}" for path in CCR09_OUTPUTS),
    ]
    if not require_empty:
        protected.append(":(exclude)workspace/src/odom_estimator")
    for refs in ((CCR09_BASE, execution), (CCR09_BASE, "HEAD"), ("--cached", CCR09_BASE), (CCR09_BASE,)):
        _require_ccr09(not git("diff", "--no-ext-diff", "--name-only", *refs, "--", *protected),
                       "protected tracked files differ from the CCR-09 base.")


def check_ccr09_prereg(require_empty=True, run=None):
    """Verify E4-SIM registration and return the frozen execution provenance."""
    head, setup, execution, later = _ccr09_ancestry(run)
    prereg = _ccr07_safe_path(REPO, CCR09_PREREG).read_bytes()
    _require_ccr09(sha256(prereg).hexdigest() == CCR09_PREREG_SHA256 and all(
        git("show", f"{ref}:{CCR09_PREREG}") == prereg for ref in (CCR09_A, execution, head, "")
    ), "preregistration SHA-256 or committed bytes differ from Commit A.")
    _ccr09_check_prereg_text(prereg)
    entries = load_registry()
    active = REGISTRY.read_bytes()
    _require_ccr09(all(git("show", f"{ref}:{CCR08_REGISTRY}") == active for ref in (setup, execution, head, "")),
                   "the active registry must match Commit B, execution, HEAD and the index.")
    receipt = later[0] if later else None
    if receipt is not None:
        _ccr09_check_receipt(setup, receipt, entries)
    if require_empty:
        _require_ccr09(head in (setup, receipt), "registration checks require Commit B or Commit C.")
    else:
        _require_ccr09(receipt is not None and execution != setup,
                       "the clean Commit B PASS receipt must precede official work.")
    _ccr09_check_outputs(require_empty, receipt)
    _ccr09_frozen_inputs(execution, require_empty)
    paths = changed_files(head, CCR09_BASE)
    _ccr08_check_english(paths, base=CCR09_BASE, require=_require_ccr09)
    _require_ccr09(not _NON_ENGLISH_MARKERS.search(git("log", "--format=%B", f"{CCR09_BASE}..{head}").decode()),
                   "commit messages must be in English.")
    _check_command_syntax(CCR09_IDS[1:])
    provenance = dict(base_commit=CCR09_BASE, prereg_commit=CCR09_A, prereg_sha256=CCR09_PREREG_SHA256,
                      registry_commit=setup, execution_commit=execution)
    if run is not None:
        _require_ccr09(all(run.get(key) == value for key, value in provenance.items()),
                       "recorded execution provenance differs from the frozen inputs.")
    return provenance


def audit_ccr09_registration():
    """Audit the registration on clean Commit B before recording the PASS."""
    _require_ccr09(not git("status", "--porcelain"), "CCR09-01 must execute on clean Commit B.")
    provenance = check_ccr09_prereg()
    _require_ccr09(provenance["execution_commit"] == provenance["registry_commit"],
                   "CCR09-01 must execute on clean Commit B.")
    print("CCR-09 ancestry, preregistration, English prose, registry, protected inputs and empty destinations verified.")
    print("CCR09-02 through CCR09-05 shell and Python command syntax is valid.")


CCR09_EXECUTION_BASE = "e91c9aab2265be7a377bd51b2410a8cea7ec7f34"
CCR09_ODOM_TEST = "thesis/tests/odom/test_odom_plant_and_ridge.py"


def _ccr09_execution_scope(execution, *, allow_publication=False):
    """Verify that the dataset execution commit changes only the authorized inputs."""
    _require_ccr09(git("rev-list", "--parents", "-n", "1", execution).decode().split()
                   == [execution, CCR09_EXECUTION_BASE], "dataset execution must follow the registered base.")
    paths = changed_files(execution, CCR09_EXECUTION_BASE)
    _require_ccr09({"thesis/tools/dod.py", CCR09_ODOM_TEST}.issubset(paths) and all(
        name != CCR09_PREREG and (
            name in ("thesis/tools/dod.py", CCR09_ODOM_TEST)
            or name.startswith(("thesis/ml/odom/", "thesis/experiments/e4_odom_sim/"))
        ) for name in paths
    ), "dataset execution commit contains unauthorized paths or lacks its audit and test.")
    _require_ccr09(not git("ls-files", "-z", "--", CCR09_OUTPUTS[1]), "run artifacts must be ignored.")
    if not allow_publication:
        _require_ccr09(not git("ls-files", "-z", "--", CCR09_OUTPUTS[2])
                       and not (REPO / CCR09_OUTPUTS[2]).exists(), "report results must be absent.")
    return paths


def _ccr09_dataset_receipt(execution, paths, head=None):
    head = head or git("rev-parse", "HEAD").decode().strip()
    if head == execution:
        return
    ancestry = git("rev-list", "--parents", "-n", "1", head).decode().split()
    log_path = LOG.relative_to(REPO).as_posix()
    _require_ccr09(ancestry == [head, execution] and changed_files(head, execution) == [log_path],
                   "the dataset receipt must follow execution directly and change only the DoD log.")
    before = git("show", f"{execution}:{log_path}")
    after = git("show", f"{head}:{log_path}")
    addition = after[len(before):]
    _require_ccr09(after.startswith(before) and addition.endswith(b"\n") and addition.count(b"\n") == 1,
                   "the dataset receipt must append exactly one newline-terminated record.")
    row = json.loads(addition)
    command_results = [{"command": command, "returncode": 0} for command in load_registry()["CCR09-02"]["commands"]]
    _require_ccr09(row["ticket_id"] == "CCR09-02" and row["git_head"] == execution and row["pass"] is True
                   and row["errors"] == [] and row["checked_files"] == paths
                   and row["command_results"] == command_results,
                   "the receipt must record both passing CCR09-02 commands on the execution commit.")


def audit_ccr09_dataset():
    """Audit the CCR09-02 artifacts and the receipt without modifying either."""
    from experiments.e4_odom_sim.official import ROOT, _provenance, _read_json, verify_run

    _require_ccr09(not git("status", "--porcelain"), "the dataset audit requires a clean working tree.")
    manifest = _read_json(ROOT, "manifest.json")
    execution = check_ccr09_prereg(require_empty=False, run=manifest["provenance"])
    paths = _ccr09_execution_scope(execution["execution_commit"])
    _ccr09_dataset_receipt(execution["execution_commit"], paths)
    verify_run(ROOT, manifest, _provenance(execution, paths, git))
    print("CCR-09 frozen inputs, trajectory replay, G5 coverage and Validation-only baselines verified.")
    for split, totals in manifest["coverage"].items():
        print(f"{split}: {totals['accepted']}/{totals['scheduled']} accepted; {totals['rejected']} rejected.")


CCR09_TRAINING_BASE = "4c565c8c46e08ea3ce0e56b2d41a601170596d79"
CCR09_TRAINING_TEST = "thesis/tests/odom/test_odom_training_and_export.py"
CCR09_NOTES = ("thesis/BACKLOG_AND_STATUS.md", "thesis/ARCHITECTURE_AND_PLAN.md")


def _ccr09_training_scope(execution, *, require_execution_head=False, receipt_commit=None,
                          allow_publication=False):
    _require_ccr09(not git("status", "--porcelain"), "training and its audit require a clean working tree.")
    _require_ccr09(git("rev-list", "--parents", "-n", "1", execution).decode().split()
                   == [execution, CCR09_TRAINING_BASE], "training execution must directly follow CCR09-02.")
    paths = changed_files(execution, CCR09_TRAINING_BASE)
    _require_ccr09({"thesis/tools/dod.py", CCR09_TRAINING_TEST}.issubset(paths) and all(
        name != CCR09_PREREG and (
            name in ("thesis/tools/dod.py", CCR09_TRAINING_TEST)
            or name.startswith(("thesis/ml/odom/", "thesis/experiments/e4_odom_sim/"))
        ) for name in paths
    ), "training execution contains unauthorized paths or lacks its audit and test.")
    dataset_execution = git("rev-parse", f"{CCR09_TRAINING_BASE}^").decode().strip()
    dataset_paths = _ccr09_execution_scope(dataset_execution, allow_publication=allow_publication)
    _ccr09_dataset_receipt(dataset_execution, dataset_paths, CCR09_TRAINING_BASE)
    _require_ccr09(bool(git("check-ignore", "--", CCR09_OUTPUTS[1])),
                   "official training outputs must be gitignored.")
    for name in CCR09_NOTES:
        _require_ccr09(bool(git("check-ignore", "--no-index", "--", name))
                       and not git("ls-files", "-z", "--", name)
                       and not git("ls-tree", "-z", "HEAD", "--", name),
                       f"local PM note must stay ignored and untracked: {name}.")
    head = git("rev-parse", "HEAD").decode().strip()
    if head == execution and receipt_commit is None:
        return paths
    _require_ccr09(not require_execution_head, "generate official artifacts on clean Commit 1 only.")
    receipt = receipt_commit or head
    _require_ccr09(git("merge-base", receipt, head).decode().strip() == receipt,
                   "the training receipt must be an ancestor of HEAD.")
    log_path = LOG.relative_to(REPO).as_posix()
    _require_ccr09(git("rev-list", "--parents", "-n", "1", receipt).decode().split() == [receipt, execution]
                   and changed_files(receipt, execution) == [log_path],
                   "the training receipt must follow execution directly and change only the DoD log.")
    before = git("show", f"{execution}:{log_path}")
    after = git("show", f"{receipt}:{log_path}")
    addition = after[len(before):]
    _require_ccr09(after.startswith(before) and addition.endswith(b"\n") and addition.count(b"\n") == 1,
                   "the training receipt must append exactly one newline-terminated record.")
    row = json.loads(addition)
    commands = [{"command": command, "returncode": 0} for command in load_registry()["CCR09-03"]["commands"]]
    _require_ccr09(row["ticket_id"] == "CCR09-03" and row["git_head"] == execution and row["pass"] is True
                   and row["errors"] == [] and row["checked_files"] == paths and row["command_results"] == commands,
                   "the receipt must certify both passing CCR09-03 commands on the execution commit.")
    return paths


def audit_ccr09_training(*, receipt_commit=None, allow_publication=False):
    """Verify frozen CCR09-03 inputs, models, evaluation and receipt without writes."""
    from experiments.e4_odom_sim.training import (
        EVALUATION, FIXTURE, ROOT, TRAINING, _provenance_training, _read_json, _run,
    )

    manifest = _read_json(ROOT, TRAINING)
    execution = check_ccr09_prereg(require_empty=False, run=manifest["provenance"])
    paths = _ccr09_training_scope(execution["execution_commit"], receipt_commit=receipt_commit,
                                  allow_publication=allow_publication)
    provenance = _provenance_training(execution, paths, git)
    if (ROOT / "ros").exists():
        # Keep the frozen trainer's inventory check scoped to its two tickets.
        # The temporary view contains only verified historical files.
        history = _ccr09_historical_artifacts(ROOT)
        with TemporaryDirectory(prefix="ccr09-training-audit-") as directory:
            view = Path(directory)
            for name in history:
                path = view / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(ROOT / name)
            receipt, error = _run(view, provenance, audit=True)
    else:
        receipt, error = _run(ROOT, provenance, audit=True)
    print("CCR-09: 15 deterministic schedules, 60,000 updates and 15 opset-17 ONNX exports verified.")
    print("CCR-09: G8 Validation freeze, ID/OOD metrics and paired trajectory bootstrap verified.")
    print(f"CCR-09: maximum ONNX parity error {error:.9g}.")
    for name in (TRAINING, EVALUATION, FIXTURE):
        print(f"{name} SHA-256 {receipt['artifacts'][name]}")


CCR09_TRAINING_RECEIPT = "a22af1bfd0b82d7ea9ffeb49c687aeaf711f917c"
CCR09_ROS_TEST = "thesis/tests/odom/test_odom_ros_contract.py"
CCR09_ROS_PACKAGE = "workspace/src/odom_estimator"
CCR09_RUN_ROOT = REPO / "thesis/runs/e4_odom_sim"
CCR09_ROS_ROOT = CCR09_RUN_ROOT / "ros"
CCR09_ROS_FIXTURES = {
    "ridge_k20.json": "baselines/ridge_k20.json",
    "norm_k20.json": "baselines/norm_k20.json",
    "mlp_k20_s0.onnx": "onnx/mlp_k20_s0.onnx",
    "mlp_k20_s0.json": "onnx/mlp_k20_s0.json",
    "real_windows.npy": "onnx/real_windows.npy",
    "mlp_k20_s0_edges.npy": "onnx/mlp_k20_s0_edges.npy",
    "validation_21000000.npz": "observed/validation/21000000.npz",
    "validation_21000001.npz": "observed/validation/21000001.npz",
}
CCR09_ROS_EVIDENCE = {
    "build.log", "test.log", "test-result.log", "odom-test-result.log", "smoke.log",
    "parity.json", "live_chain.json", "timing_samples.json",
}
CCR09_ROS_MODES = {"nominal", "ridge", "mlp"}
CCR09_MLP_FIXTURE_SHA256 = "cb9f76e5f88cd13e012789c970f799415fa9b45ea1c16b094ccd57bb1cd15b0e"


def _ccr09_historical_artifacts(root):
    """Authenticate the complete scientific inventories against the audited manifests."""
    locks = {
        "manifest.json": "477b46c01d4afceb4e18b1edca2b7b517b30e95887f4ea343fa48bf080bebb0a",
        "training/receipt.json": "0e4499b0269669cf37e59a8e177c3c32620f63d2de982f8351f2792659168ac2",
    }
    manifests = {}
    for name, digest in locks.items():
        path = _ccr07_safe_path(root, name)
        _require_ccr09(_ccr07_file_hash(path) == digest, f"historical manifest SHA-256 mismatch for {name}.")
        manifests[name] = json.loads(path.read_bytes())
    dataset = manifests["manifest.json"]
    training = manifests["training/receipt.json"]
    _require_ccr09(dataset["format"] == "ccr09-02/1" and training["schema"] == "ccr09-03/1"
                   and training["dataset_manifest_sha256"] == locks["manifest.json"],
                   "the audited dataset and training manifests are inconsistent.")
    files = locks | dataset["artifacts"] | training["artifacts"]
    _require_ccr09(len(files) == len(locks) + len(dataset["artifacts"]) + len(training["artifacts"]),
                   "historical artifact inventories overlap.")
    inventory = {path.relative_to(root).as_posix() for path in root.rglob("*")
                 if path.is_file() and path.relative_to(root).parts[0] != "ros"}
    _require_ccr09(inventory == files.keys(), "the historical run artifact inventory differs.")
    for name, digest in files.items():
        _require_ccr09(_ccr07_file_hash(_ccr07_safe_path(root, name)) == digest,
                       f"historical SHA-256 mismatch for {name}.")
    return files


def _ccr09_ros_scope(execution, *, receipt_commit=None):
    _require_ccr09(not git("status", "--porcelain"), "the ROS audit requires a clean working tree.")
    _require_ccr09(isinstance(execution, str) and re.fullmatch(r"[a-f0-9]{40}", execution)
                   and git("rev-list", "--parents", "-n", "1", execution).decode().split()
                   == [execution, CCR09_TRAINING_RECEIPT], "ROS execution must follow the CCR09-03 receipt.")
    paths = changed_files(execution, CCR09_TRAINING_RECEIPT)
    _require_ccr09({"thesis/tools/dod.py", CCR09_ROS_TEST}.issubset(paths)
                   and any(name.startswith(f"{CCR09_ROS_PACKAGE}/") for name in paths)
                   and all(name in {"thesis/tools/dod.py", CCR09_ROS_TEST}
                           or name.startswith(f"{CCR09_ROS_PACKAGE}/") for name in paths),
                   "ROS execution commit contains unauthorized paths or lacks the package, audit or test.")
    runs, results = CCR09_OUTPUTS[1:]
    _require_ccr09(bool(git("check-ignore", "--", CCR09_ROS_ROOT.relative_to(REPO).as_posix()))
                   and not git("ls-files", "-z", "--", runs),
                   "run artifacts must stay ignored and untracked.")
    head = git("rev-parse", "HEAD").decode().strip()
    if receipt_commit is None:
        _require_ccr09(not git("ls-files", "-z", "--", results)
                       and not git("ls-tree", "-z", "HEAD", "--", runs, results)
                       and not (REPO / results).exists(), "report results must be absent for CCR09-04.")
    else:
        _require_ccr09(git("merge-base", receipt_commit, head).decode().strip() == receipt_commit
                       and not git("ls-tree", "-z", receipt_commit, "--", runs, results),
                       "the historical ROS receipt must precede publication.")
        head = receipt_commit
    if head == execution:
        return
    log = LOG.relative_to(REPO).as_posix()
    _require_ccr09(git("rev-list", "--parents", "-n", "1", head).decode().split() == [head, execution]
                   and changed_files(head, execution) == [log],
                   "the ROS receipt must directly follow execution and change only the DoD log.")
    before = git("show", f"{execution}:{log}")
    after = git("show", f"{head}:{log}")
    addition = after[len(before):]
    _require_ccr09(after.startswith(before) and addition.endswith(b"\n") and addition.count(b"\n") == 1,
                   "the ROS receipt must append exactly one newline-terminated record.")
    row = json.loads(addition)
    commands = [{"command": command, "returncode": 0} for command in load_registry()["CCR09-04"]["commands"]]
    _require_ccr09(row["ticket_id"] == "CCR09-04" and row["git_head"] == execution and row["pass"] is True
                   and row["errors"] == [] and row["checked_files"] == paths and row["command_results"] == commands,
                   "the receipt must certify both passing CCR09-04 commands on the execution commit.")


def _ccr09_ros_fixtures(historical):
    fixtures = REPO / CCR09_ROS_PACKAGE / "test/fixtures"
    inventory = {path.name: _ccr07_file_hash(path) for path in fixtures.iterdir() if path.is_file()}
    _require_ccr09(inventory.keys() == CCR09_ROS_FIXTURES.keys() | {"python_reference.json"}
                   and all(inventory[name] == historical[origin] for name, origin in CCR09_ROS_FIXTURES.items())
                   and inventory["mlp_k20_s0.onnx"] == CCR09_MLP_FIXTURE_SHA256,
                   "vendored fixtures differ from the audited Python artifacts.")
    reference = json.loads((fixtures / "python_reference.json").read_bytes())
    _require_ccr09(reference["schema"] == "ccr09-04-reference/1"
                   and reference["checkpoint_sha256"] == historical["training/mlp_k20_s0.npz"]
                   and reference["source_sha256"] == {name: inventory[name] for name in CCR09_ROS_FIXTURES},
                   "the frozen Python reference does not identify its audited inputs.")
    return inventory


def _ccr09_ros_timing(report, raw):
    timing = report["timing"]
    _require_ccr09(timing["source"] == "validation_21000000.npz"
                   and timing["warm_up"] == raw["warm_up"] == 500
                   and timing["timed_ticks"] == raw["timed_ticks"] == 10_000
                   and raw["ort"] == report["runtime"]["onnxruntime"]
                   and set(timing["modes"]) == set(raw["samples_ns"]) == CCR09_ROS_MODES,
                   "G9 timing provenance, mode inventory or tick count differs.")
    for mode, samples in raw["samples_ns"].items():
        _require_ccr09(len(samples) == 10_000 and all(type(value) is int and value >= 0 for value in samples),
                       f"G9 timing samples are invalid for {mode}.")
        samples = sorted(samples)
        p95 = samples[math.ceil(0.95 * len(samples)) - 1]
        p99 = samples[math.ceil(0.99 * len(samples)) - 1]
        maximum = samples[-1]
        misses = sum(value > 20_000_000 for value in samples)
        summary = timing["modes"][mode]
        _require_ccr09(summary == {
            "median_ns": statistics.median(samples), "p95_ns": p95, "p99_ns": p99,
            "max_ns": maximum, "misses_over_20_ms": misses, "strict_max_below_1_ms": maximum < 1_000_000,
        } and summary["strict_max_below_1_ms"] is (maximum < 1_000_000),
            f"G9 timing summary differs from raw samples for {mode}.")
        _require_ccr09(p99 < 1_000_000 and misses == 0, f"G9 timing gate failed for {mode}.")


def _ccr09_ros_check_report(root, report, fixtures):
    _require_ccr09(report["schema"] == "ccr09-04/1"
                   and report["label"] == "E4-SIM — synthetic pre-hardware evaluation."
                   and report["fixture_sha256"] == fixtures, "invalid G9 schema, label or fixture SHA-256.")
    _require_ccr09(set(report["evidence_sha256"]) == CCR09_ROS_EVIDENCE
                   and {path.name for path in root.iterdir()} == CCR09_ROS_EVIDENCE | {"g9.json"},
                   "G9 evidence inventory differs.")
    for name, digest in report["evidence_sha256"].items():
        _require_ccr09(_ccr07_file_hash(_ccr07_safe_path(root, name)) == digest,
                       f"G9 evidence SHA-256 mismatch for {name}.")

    runtime = report["runtime"]
    _require_ccr09(runtime["ros_distro"] == "humble" and runtime["build_type"] == "Release"
                   and runtime["architecture"] in {"aarch64", "x86_64"} and runtime["os"].startswith("Ubuntu 22.04")
                   and re.fullmatch(r"sha256:[a-f0-9]{64}", runtime["docker_image_id"])
                   and all(isinstance(runtime[key], str) and runtime[key].strip()
                           for key in ("kernel", "rclcpp", "rmw", "python", "compiler", "onnxruntime")),
                   "G9 requires Docker Humble architecture and runtime metadata.")

    colcon = report["colcon"]
    for key, name in (("all", "test-result.log"), ("odom", "odom-test-result.log")):
        log = (root / name).read_text()
        match = re.search(r"Summary:\s+(\d+) tests?, (\d+) errors?, (\d+) failures?, (\d+) skipped", log)
        _require_ccr09(match is not None, f"missing colcon test result in {name}.")
        totals = dict(zip(("tests", "errors", "failures", "skipped"), map(int, match.groups())))
        _require_ccr09(colcon[key] == totals and totals["errors"] == totals["failures"] == totals["skipped"] == 0,
                       f"colcon totals differ or include failed or skipped tests in {name}.")
    _require_ccr09(colcon["all"]["tests"] - colcon["odom"]["tests"] == colcon["historical_tests"] == 50
                   and colcon["odom"]["tests"] >= 7, "G9 historical or new test count differs.")
    smoke = (root / "smoke.log").read_text()
    hz = re.search(r"/talos/obs\s+rate\s*=\s*([\d.]+)\s*Hz", smoke)
    _require_ccr09("[smoke] checks rc=0 launch rc=0" in smoke and "[smoke] PASS" in smoke and hz is not None
                   and report["smoke"] == {"passed": True, "obs_hz": float(hz.group(1))}
                   and 45 <= report["smoke"]["obs_hz"] <= 55, "unmodified smoke test did not pass.")

    def evidence(name):
        return json.loads((root / name).read_bytes())

    parity = report["parity"]
    _require_ccr09(parity == evidence("parity.json") and parity["exact_windows"] == 3964
                   and parity["residual_windows_per_model"] == 1212 and parity["ticks_per_mode"] == 2000
                   and set(parity["modes"]) == CCR09_ROS_MODES, "G9 parity coverage differs.")
    for mode, maxima in parity["modes"].items():
        _require_ccr09(set(maxima) == {"residual_max_abs", "twist_max_abs", "pose_max_abs"}
                       and all(type(value) in (float, int) and 0 <= value <= 1e-5 for value in maxima.values()),
                       f"G9 Python parity exceeded 1e-5 for {mode}.")
    chain = report["live_chain"]
    authorities = {
        "/talos/odom_est": ["odom_estimator"], "/talos/obs": ["obs_builder"],
        "/talos/cmd_policy": ["policy_node"], "/talos/cmd_applied": ["shield_adapter_node"],
    }
    consumers = {
        "/talos/odom_est": {"obs_builder", "shield_adapter_node"}, "/talos/obs": {"policy_node"},
        "/talos/cmd_policy": {"shield_adapter_node"}, "/talos/cmd_applied": {"obs_builder", "odom_estimator"},
    }
    _require_ccr09(chain == evidence("live_chain.json") and chain["publishers"] == authorities
                   and all(set(chain["consumers"][topic]) >= expected for topic, expected in consumers.items())
                   and chain["message_counts"].keys() == authorities.keys()
                   and all(count >= 20 for count in chain["message_counts"].values())
                   and chain["learned_odometry_ticks"] > 0 and chain["odom_mode"] == "mlp"
                   and chain["shield_mode"] == "AEGIS" and chain["policy"] == "d3_uniform_0_u10872.onnx"
                   and chain["observation_twist_match"] is True and chain["command_feedback_observed"] is True,
                   "G9 live chain traffic, endpoint authority or command feedback differs.")
    _ccr09_ros_timing(report, evidence("timing_samples.json"))


def audit_ccr09_ros():
    """Verify G9 provenance, audited fixtures and measured evidence without writing files."""
    root = _ccr07_safe_path(REPO, CCR09_ROS_ROOT.relative_to(REPO))
    report = json.loads((root / "g9.json").read_bytes())
    _ccr09_ros_scope(report["execution_commit"])
    historical = _ccr09_historical_artifacts(CCR09_RUN_ROOT)
    training = json.loads((CCR09_RUN_ROOT / "training/manifest.json").read_bytes())
    provenance = check_ccr09_prereg(require_empty=False, run=training["provenance"])
    _ccr09_training_scope(provenance["execution_commit"], receipt_commit=CCR09_TRAINING_RECEIPT)
    check_ccr09_prereg(require_empty=False, run=provenance | {"execution_commit": report["execution_commit"]})
    _ccr09_ros_check_report(root, report, _ccr09_ros_fixtures(historical))
    print("CCR-09 G9: frozen CCR09-02/03 artifacts, fixtures and historical receipts verified.")
    print(f"CCR-09 G9: {report['colcon']['all']['tests']} colcon tests and unchanged smoke passed "
          f"at {report['smoke']['obs_hz']:.2f} Hz.")
    for mode in ("nominal", "ridge", "mlp"):
        row = report["timing"]["modes"][mode]
        print(f"CCR-09 G9 {mode}: p99 {row['p99_ns'] / 1e6:.6f} ms, "
              f"max {row['max_ns'] / 1e6:.6f} ms, {row['misses_over_20_ms']} deadline misses.")

CCR09_REPORT_BASE = "7d5b6d352ebd67a68baf88b6da000f1b4cf57a39"
CCR09_REPORT_TEST = "thesis/tests/odom/test_odom_report_and_bag.py"
CCR09_G9_SHA256 = "acb5224274ec5a9b24a97788283fe04080b6d4cd6aab265d03069c2bbf204edc"


def _ccr09_report_execution(execution):
    _require_ccr09(not git("status", "--porcelain"), "publication and audit require a clean working tree.")
    _require_ccr09(isinstance(execution, str) and re.fullmatch(r"[a-f0-9]{40}", execution)
                   and git("rev-list", "--parents", "-n", "1", execution).decode().split()
                   == [execution, CCR09_REPORT_BASE], "publication execution must directly follow CCR09-04.")
    paths = changed_files(execution, CCR09_REPORT_BASE)
    _require_ccr09({"thesis/tools/dod.py", CCR09_REPORT_TEST}.issubset(paths) and all(
        path != CCR09_PREREG and (path in {"thesis/tools/dod.py", CCR09_REPORT_TEST}
                                 or path.startswith(("thesis/ml/odom/", "thesis/experiments/e4_odom_sim/")))
        for path in paths
    ), "publication execution contains unauthorized paths or lacks the audit and test.")
    _require_ccr09(not git("ls-tree", "-z", execution, "--", *CCR09_OUTPUTS[1:]),
                   "the execution commit must contain no run or publication artifacts.")
    for name in CCR09_NOTES:
        _require_ccr09(bool(git("check-ignore", "--no-index", "--", name)) and not git("ls-files", "-z", "--", name),
                       f"the local PM note must stay ignored and untracked: {name}.")
    return paths


def _ccr09_report_inputs(execution):
    """Authenticate historical receipts and artifacts before generation or replay."""
    paths = _ccr09_report_execution(execution)
    history = _ccr09_historical_artifacts(CCR09_RUN_ROOT)
    training = json.loads((CCR09_RUN_ROOT / "training/manifest.json").read_bytes())
    training_execution = check_ccr09_prereg(require_empty=False, run=training["provenance"])
    _ccr09_training_scope(training_execution["execution_commit"], receipt_commit=CCR09_TRAINING_RECEIPT,
                          allow_publication=True)
    root = _ccr07_safe_path(REPO, CCR09_ROS_ROOT.relative_to(REPO))
    g9_path = _ccr07_safe_path(root, "g9.json")
    _require_ccr09(_ccr07_file_hash(g9_path) == CCR09_G9_SHA256, "immutable G9 report SHA-256 differs.")
    ros = json.loads(g9_path.read_bytes())
    _ccr09_ros_scope(ros["execution_commit"], receipt_commit=CCR09_REPORT_BASE)
    _ccr09_ros_check_report(root, ros, _ccr09_ros_fixtures(history))
    publication = check_ccr09_prereg(require_empty=False, run=training_execution | {"execution_commit": execution})
    source_paths = set(paths) | set(git(
        "ls-tree", "-r", "--name-only", execution, "--", "thesis/ml/odom", "thesis/experiments/e4_odom_sim"
    ).decode().splitlines()) | {CCR08_REGISTRY, "thesis/pyproject.toml", "thesis/uv.lock"}
    return {
        "publication": publication,
        "historical_receipts": dict(zip(CCR09_IDS[:4], (
            CCR09_EXECUTION_BASE, CCR09_TRAINING_BASE, CCR09_TRAINING_RECEIPT, CCR09_REPORT_BASE,
        ), strict=True)),
        "publication_source_sha256": {name: sha256(git("show", f"{execution}:{name}")).hexdigest()
                                      for name in sorted(source_paths)},
        "run_artifact_sha256": history | {"ros/g9.json": CCR09_G9_SHA256}
        | {f"ros/{name}": digest for name, digest in ros["evidence_sha256"].items()},
    }, ros


def _ccr09_report_scope(execution, publication_files):
    _ccr09_report_execution(execution)
    head = git("rev-parse", "HEAD").decode().strip()
    log = LOG.relative_to(REPO).as_posix()
    publication = head
    if changed_files(head, f"{head}^") == [log]:
        publication = git("rev-parse", f"{head}^").decode().strip()
        before = git("show", f"{publication}:{log}")
        after = git("show", f"{head}:{log}")
        addition = after[len(before):]
        _require_ccr09(after.startswith(before) and addition.endswith(b"\n") and addition.count(b"\n") == 1,
                       "the publication receipt must append exactly one newline-terminated record.")
        row = json.loads(addition)
        commands = [{"command": command, "returncode": 0} for command in load_registry()["CCR09-05"]["commands"]]
        _require_ccr09(row["ticket_id"] == "CCR09-05" and row["git_head"] == publication
                       and row["pass"] is True and row["errors"] == [] and row["checked_files"] == sorted(publication_files)
                       and row["command_results"] == commands,
                       "the receipt must certify both CCR09-05 commands on the publication commit.")
    _require_ccr09(git("rev-list", "--parents", "-n", "1", publication).decode().split()
                   == [publication, execution] and set(changed_files(publication, execution)) == publication_files,
                   "the publication commit must directly follow execution and contain only the complete report inventory.")
    if head != publication:
        _require_ccr09(git("rev-list", "--parents", "-n", "1", head).decode().split() == [head, publication],
                       "the receipt must directly follow publication.")


def _ccr09_report_figures(directory, summary):
    from PIL import Image
    from experiments.e4_odom_sim.figures import render_figures
    from experiments.e4_odom_sim.publication import FIGURE_FILES

    digests = summary["provenance"]["figure_sha256"]
    _require_ccr09(digests.keys() == FIGURE_FILES, "the SHA-256 inventory must cover every figure file.")
    for name in sorted(FIGURE_FILES):
        path = _ccr07_safe_path(directory, name)
        data = path.read_bytes()
        _require_ccr09(len(data) > 1024 and sha256(data).hexdigest() == digests[name],
                       f"figure file is empty or differs from its SHA-256 for {name}.")
        if path.suffix == ".png":
            with Image.open(path) as figure:
                _require_ccr09(figure.format == "PNG" and figure.info.get("Description") == summary["label"]
                               and figure.width > 500 and figure.height > 300,
                               f"PNG format, label or dimensions are invalid for {name}.")
                figure.verify()
        else:
            _require_ccr09(data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
                           and re.search(rb"/Type\s*/Page\b", data) is not None
                           and re.search(rb"/Contents\s+\d+\s+0\s+R", data) is not None,
                           f"PDF format or nonempty page content is invalid for {name}.")
    with TemporaryDirectory(prefix="ccr09-figure-audit-") as temp:
        rendered = Path(temp)
        render_figures(rendered, summary["simulation"], summary["ros2_integration"])
        _require_ccr09(all(_ccr07_file_hash(rendered / name) == digest for name, digest in digests.items()),
                       "one or more PNG or PDF figures differ from their scientific replay.")


def _ccr09_report_text(report, expected):
    paragraphs = report.removesuffix("\n").split("\n\n")
    _require_ccr09(report == expected and not _NON_ENGLISH_MARKERS.search(report)
                   and all(paragraphs.count(disclosure) == 1 for disclosure in CCR09_DISCLOSURES),
                   "report.md is inconsistent with the summary, English prose or required disclosures.")


def audit_ccr09_report():
    """Recompute and verify G10–G11 on the publication or its receipt commit."""
    from experiments.e4_odom_sim.official import _json_bytes
    from experiments.e4_odom_sim.publication import (
        INVENTORY, RESULTS, build_summary, check_report_links, render_report,
    )

    directory = _ccr07_safe_path(REPO, RESULTS)
    _require_ccr09({path.name for path in directory.iterdir()} == INVENTORY, "the publication inventory differs.")
    summary_path = _ccr07_safe_path(directory, "summary.json")
    report_path = _ccr07_safe_path(directory, "report.md")
    stored = json.loads(summary_path.read_bytes())
    execution = stored["execution_commit"]
    _ccr09_report_scope(execution, {(RESULTS / path).as_posix() for path in INVENTORY})
    provenance, ros = _ccr09_report_inputs(execution)
    audit_ccr09_training(receipt_commit=CCR09_TRAINING_RECEIPT, allow_publication=True)
    expected = build_summary(CCR09_RUN_ROOT, provenance, ros, CCR09_DISCLOSURES)
    expected["provenance"]["figure_sha256"] = stored["provenance"]["figure_sha256"]
    _require_ccr09(_json_bytes(expected) == summary_path.read_bytes(),
                   "summary.json differs from the recomputed run records and provenance.")
    report = report_path.read_text(encoding="utf-8")
    _ccr09_report_text(report, render_report(expected))
    links = check_report_links(report, directory, REPO)
    _ccr09_report_figures(directory, expected)
    fixture = runpy.run_path(str(REPO / CCR09_REPORT_TEST))["verify_bag_fixtures"]
    with TemporaryDirectory(prefix="ccr09-rosbag-audit-") as temp:
        displacement, design = fixture(Path(temp))
    print("CCR-09 G10: ODOM-1 synthetic SQLite3/CDR round-trip, IMU-2 and irregular scan overlap verified.")
    print(f"CCR-09 G10: maximum asynchronous displacement error {displacement:.9g} m and Ridge design error {design:.9g}.")
    print("CCR-09 G11: CCR09-01 through CCR09-04 receipts and immutable run records verified.")
    print("CCR-09 G11: recomputed denominators, metrics, CIs and Validation selection match the publication.")
    print(f"CCR-09 G11: six PNG/PDF pairs, {links} relative links and six verbatim disclosures verified.")
    print(f"summary.json SHA-256 {_ccr07_file_hash(summary_path)}")
    print(f"report.md SHA-256 {_ccr07_file_hash(report_path)}")



def changed_files(head, base):
    options = ["--name-only", "-z", "--no-renames"]
    if base is not None:
        commit = git("rev-parse", "--verify", "--end-of-options", base + "^{commit}").decode().strip()
        changes = git("diff", *options, f"{commit}..{head}", "--")
    elif len(git("rev-list", "--parents", "-n", "1", head).split()) == 1:
        changes = git("diff-tree", "--root", "--no-commit-id", "-r", *options, head, "--")
    else:
        changes = git("diff", *options, f"{head}~1..{head}", "--")
    if base is None:
        changes += git("diff", "--cached", *options, head, "--")
        changes += git("diff", *options, "--")
    return sorted({os.fsdecode(path) for path in changes.split(b"\0") if path})


def run_ticket(ticket, entry, base):
    results, errors, files = [], [], []
    for command in entry["commands"]:
        print(f"$ {command}", flush=True)
        result = subprocess.run(command, cwd=THESIS, shell=True)
        results.append({"command": command, "returncode": result.returncode})
        if result.returncode:
            errors.append(f"Command {len(results)} exited with {result.returncode}")
    head = None
    try:
        head = git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
        files = changed_files(head, base)
        for path in files:
            if not any(fnmatchcase(path, pattern) for pattern in entry["allowed_paths"]):
                errors.append(f"Outside allowed_paths: {path}")
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
    record = dict(timestamp=datetime.now(timezone.utc).isoformat(), ticket_id=ticket,
                  git_head=head, checked_files=files, command_results=results, errors=errors)
    record["pass"] = not errors
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    print(f"{ticket} {'FAIL' if errors else 'PASS'}")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


def summary():
    with LOG.open(encoding="utf-8") as stream:
        recent = deque((line for line in stream if line.strip()), maxlen=10)
    if not recent:
        print("Jurnalul DoD este gol.")
    for line in recent:
        record = json.loads(line)
        status = "PASS" if record["pass"] else "FAIL"
        print(record["timestamp"], record["ticket_id"], status, (record["git_head"] or "no HEAD")[:12])
        for error in record["errors"]:
            print("  ", error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("ticket", nargs="?", choices=sorted(IDS))
    parser.add_argument("--base", help="compare this Git ref to HEAD")
    args = parser.parse_args()
    if args.base is not None and args.ticket is None:
        parser.error("--base requires a ticket")
    try:
        if args.summary:
            summary()
            return 0
        entries = load_registry()
        if args.selftest:
            with LOG.open("r+", encoding="utf-8"):
                pass
            print(f"OK: {len(entries)} tickets. Audit log is accessible.")
            return 0
        return run_ticket(args.ticket, entries[args.ticket], args.base)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
