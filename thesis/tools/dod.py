"""Run a Sprint 1 Definition of Done from the thesis directory."""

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
IDS = {"S1-00b", *(f"S1-{n:02d}" for n in range(24))}


def load_registry():
    entries = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or entries.keys() != IDS:
        raise ValueError("Registry must contain S1-00, S1-00b and S1-01 through S1-23")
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
