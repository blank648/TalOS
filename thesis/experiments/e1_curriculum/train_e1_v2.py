"""Train the 15 preregistered E1-v2 policies on D2/train."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ml.dataset.schema import file_sha256
from ml.train_bc import train_bc
from tools.dod import check_ccr05_prereg


THESIS = Path(__file__).resolve().parents[2]
DATASET = THESIS / "data/d2"
RUNS = THESIS / "runs/e1_v2"
REGIMES = ("Curriculum", "Uniform", "Anti")
PHASE1, UPDATES = 1201, 3603
CHECKPOINTS = [round(k * UPDATES / 10) for k in range(1, 11)]


def _check_execution(execution_commit: str) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=THESIS, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=THESIS, text=True)
    if head != execution_commit or status:
        raise ValueError("E1-v2 requires a clean working tree at the execution commit")


def main() -> None:
    provenance, _ = check_ccr05_prereg(require_empty=False)
    _check_execution(provenance["execution_commit"])
    manifest_path = DATASET / "manifest.json"
    manifest_sha256 = file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    check_ccr05_prereg(require_empty=False, run=manifest["provenance"])
    for path, digest in manifest["file_sha256"].items():
        if file_sha256(DATASET / path) != digest:
            raise ValueError(f"D2 file differs from its manifest: {path}")

    RUNS.mkdir(parents=True)
    try:
        with TemporaryDirectory(prefix=".training-", dir=RUNS) as staging:
            stage = Path(staging)
            runs = []
            for seed in range(5):
                triplet = []
                for regime in REGIMES:
                    relative_dir = Path("policies") / f"{regime.lower()}_{seed}"
                    summary = train_bc(
                        DATASET, stage / relative_dir, regime=regime, seed=seed,
                        masked_obs_indices=(3,), record_audit=True,
                    )
                    if (summary["phase1_end_update"], summary["U"]) != (PHASE1, UPDATES):
                        raise ValueError("D2 batch budget differs from the E1-v2 contract")
                    checkpoint_paths = {
                        str(entry["update"]): (relative_dir / entry["path"]).as_posix()
                        for entry in summary["checkpoints"]
                    }
                    if set(map(int, checkpoint_paths)) != {PHASE1, *CHECKPOINTS}:
                        raise ValueError("Missing or unexpected E1-v2 checkpoints")
                    row = {key: value for key, value in summary.items() if key != "loss"}
                    row.update(
                        provenance=provenance,
                        manifest_sha256=manifest_sha256,
                        checkpoints=CHECKPOINTS,
                        checkpoint_paths=checkpoint_paths,
                        consumed_indices=(relative_dir / summary["consumed_indices"]).as_posix(),
                        final_mse=summary["loss"][-1],
                    )
                    triplet.append(row)
                    print(f"{seed} {regime} |L|={PHASE1} U={UPDATES} MSE={row['final_mse']:.9g}", flush=True)
                for key in ("initial_weights_sha256", "batch_multiset_hash"):
                    if len({row[key] for row in triplet}) != 1:
                        raise ValueError(f"Seed {seed}: {key} differs across regimes")
                runs.extend(triplet)
            _check_execution(provenance["execution_commit"])
            training = stage / "training.json"
            training.write_text(json.dumps({"runs": runs}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            (stage / "policies").replace(RUNS / "policies")
            training.replace(RUNS / "training.json")
    finally:
        if not any(RUNS.iterdir()):
            RUNS.rmdir()


if __name__ == "__main__":
    main()
