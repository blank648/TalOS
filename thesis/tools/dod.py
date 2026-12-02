"""Run a C1 or C2 Definition of Done from the thesis directory."""

import argparse
from collections import deque
from datetime import datetime, timezone
from fnmatch import fnmatchcase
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
IDS = {"S1-00b", *(f"S1-{n:02d}" for n in range(24)), *(f"S2-{n:02d}" for n in range(1, 7))}


def load_registry():
    entries = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or entries.keys() != IDS:
        raise ValueError("Registry must contain S1-00b, S1-00 through S1-23 and S2-01 through S2-06")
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
