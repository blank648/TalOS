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
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml


THESIS = Path(__file__).resolve().parents[1]
REPO = THESIS.parent
REGISTRY = THESIS / "tools/dod_registry.yaml"
LOG = THESIS / "status/dod_log.jsonl"
IDS = {"S1-00b", *(f"S1-{n:02d}" for n in range(24)), *(f"S2-{n:02d}" for n in range(1, 7)),
       *(f"CCR05-{n:02d}" for n in range(1, 5)), *(f"CCR06-{n:02d}" for n in range(1, 5)),
       *(f"CCR07-{n:02d}" for n in range(1, 5))}


def load_registry():
    entries = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or entries.keys() != IDS:
        raise ValueError("Registry must contain S1-00b, S1-00 through S1-23, S2-01 through S2-06, "
                         "and CCR05-01 through CCR07-04 across CCR-05, CCR-06, and CCR-07")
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


def _ccr07_check_english():
    """Check new prose and parsed Python docstrings for Romanian text markers."""
    markers = re.compile(
        r"[\u0103\u00e2\u00ee\u0219\u021b\u015f\u0163]|"
        r"\b(?:aprobat|aprobata|artefacte|avem|comenzi|fara|fisier|gresit|intrari|lipsesc|"
        r"preregistrare|pentru|rulare|rularii|sunt|trebuie|verifica|verificare)\b",
        re.IGNORECASE,
    )
    new_registry = REGISTRY.read_bytes()
    old_registry = git("show", f"{CCR07_BASE}:thesis/tools/dod_registry.yaml")
    if not new_registry.startswith(old_registry):
        raise ValueError("CCR-07 must preserve the previous 39 registry entries byte for byte.")
    entries = yaml.compose(new_registry)
    if len(entries.value) != 43 or {key.value for key, _ in entries.value} != IDS:
        raise ValueError("CCR-07 registry must define 43 unique tickets.")
    prose = {REGISTRY: new_registry[len(old_registry):].decode("utf-8")}
    docs_and_dod = ("ARCHITECTURE_AND_PLAN.md", "BACKLOG_AND_STATUS.md", "tools/dod.py")
    for name in docs_and_dod:
        patch = git("diff", "--no-ext-diff", "--unified=0", CCR07_BASE, "--", f"thesis/{name}").decode()
        prose[THESIS / name] = "\n".join(
            line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")
        )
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
        if path.name == "dod.py":
            source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith('r"'))
        if markers.search(source):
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
