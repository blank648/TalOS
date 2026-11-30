.PHONY: repro-smoke

define REPRO_SMOKE_SCRIPT
import json
from dataclasses import asdict
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

from ml.dataset.generate import _ShardWriter, _encode_episode
from ml.eval.rollout import evaluate_policy, select_admitted_scenarios
from ml.train_bc import train_bc
from sim2d.sim import run_admitted_episode

root = Path("runs/repro_smoke")
with (root / ".lock").open("a") as lock, TemporaryDirectory(dir=root) as directory:
    flock(lock, LOCK_EX)
    staging = Path(directory)
    data, bc, rollout = (staging / name for name in ("data", "bc", "rollout.json"))
    data.mkdir()
    writer = _ShardWriter(data, "train", capacity=4096)
    index = 0
    with (data / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for _ in range(5):
            episode = run_admitted_episode(2, "train", index)
            if not episode.success:
                raise RuntimeError(f"Expert failed on train seed {episode.scenario.episode_seed}")
            index += episode.rejections + 1
            row, frames = _encode_episode(episode, "train")
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            writer.append(frames)
    writer.flush()
    (data / "norm.json").write_text(json.dumps(writer.normalization(), allow_nan=False) + "\n",
                                    encoding="utf-8")

    summary = train_bc(data, bc, regime="Uniform", seed=0)
    last = summary["checkpoints"][-1]
    checkpoint = bc / last["path"]
    scenarios = select_admitted_scenarios(2, 2, split="rollout_eval", index_step=2)
    report = evaluate_policy(scenarios, checkpoint, split="rollout_eval")
    rollout.write_text(json.dumps({"checkpoint": last, "split": "rollout_eval", **asdict(report)},
                                  indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for path in (data / "episodes.jsonl", data / "norm.json", data / "train/shard_000.npz",
                 bc / "summary.json", checkpoint, rollout):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty smoke artifact: {path}")

    for path in (data, bc, rollout):
        target = root / path.name
        if target.exists():
            target.replace(staging / f"previous-{path.name}")
        path.replace(target)
    print(f"repro-smoke PASS ({writer.frames} train frames, Uniform seed=0, U={summary['U']}, "
          f"{report.overall.n_episodes} rollouts at N=2). Artifacts: {root}/")
endef
export REPRO_SMOKE_SCRIPT

repro-smoke:
	@mkdir -p runs/repro_smoke
	@UV_CACHE_DIR="$(abspath runs/repro_smoke/.uv-cache)" TMPDIR="$(abspath runs/repro_smoke)" \
		uv run --offline --no-sync python -B -c "$$REPRO_SMOKE_SCRIPT"
