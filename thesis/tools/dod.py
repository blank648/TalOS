"""Run a Definition of Done from the thesis directory."""

import argparse
import ast
from collections import deque
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


THESIS = Path(__file__).resolve().parents[1]
REPO = THESIS.parent
REGISTRY = THESIS / "tools/dod_registry.yaml"
LOG = THESIS / "status/dod_log.jsonl"
IDS = {"S1-00b", *(f"S1-{n:02d}" for n in range(24)), *(f"S2-{n:02d}" for n in range(1, 7)),
       *(f"CCR05-{n:02d}" for n in range(1, 5)), *(f"CCR06-{n:02d}" for n in range(1, 5))}


def load_registry():
    entries = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or entries.keys() != IDS:
        raise ValueError("Registry must contain S1-00b, S1-00 through S1-23, S2-01 through S2-06, "
                         "CCR05-01 through CCR05-04 and CCR06-01 through CCR06-04")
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
            print(f"OK: {len(entries)} tichete, jurnal accesibil.")
            return 0
        return run_ticket(args.ticket, entries[args.ticket], args.base)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
