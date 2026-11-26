"""Animated 2D debugging and demo visualizer for SIM-1 episodes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from math import cos, sin
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

# Configure a writable Matplotlib cache directory before importing matplotlib.
if "MPLCONFIGDIR" not in os.environ:
    _default_mpl = Path.home() / ".matplotlib"
    if not (_default_mpl.exists() and os.access(_default_mpl, os.W_OK)):
        _tmp_mpl = Path(tempfile.gettempdir()) / "mpl"
        _tmp_mpl.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(_tmp_mpl)

from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from .arbiter import ArbiterSnapshot, Phase
from .collision import OBB, footprint_from_base
from .scenario import sample_scenario
from .sim import AgentStep, EpisodeResult, PolicyFn, Status, Tick, run_episode
from .vehicle import VehicleState
from .world import OUTWARD, Pose, World

_RAY_ANGLES = np.deg2rad(np.arange(360, dtype=np.float64))

_ZONE_STYLE: dict[Phase, tuple[str, str, float]] = {
    Phase.FREE: ("#bbf7d0", "#16a34a", 0.45),
    Phase.RESERVED: ("#fef08a", "#ca8a04", 0.65),
    Phase.OCCUPIED: ("#fecaca", "#dc2626", 0.55),
}

_STATUS_TAG: dict[Status, str] = {
    Status.ACTIVE: "",
    Status.COLLIDED: ":COL",
    Status.DEADLOCK: ":DLK",
    Status.TIMEOUT: ":TMO",
    Status.SUCCESS: ":OK",
}

_STATUS_FILL: dict[Status, str] = {
    Status.COLLIDED: "#dc2626",
    Status.DEADLOCK: "#9333ea",
    Status.TIMEOUT: "#ea580c",
    Status.SUCCESS: "#16a34a",
}


def _resolve_writer(out: Path | str, fps: int) -> tuple[Path, PillowWriter | FFMpegWriter]:
    out_path = Path(out)
    suffix = out_path.suffix.lower()
    if suffix == ".mp4":
        if shutil.which("ffmpeg") is not None and writers.is_available("ffmpeg"):
            return out_path, FFMpegWriter(fps=fps)
        fallback = out_path.with_suffix(".gif")
        print(
            f"ffmpeg not found; falling back to GIF output at {fallback}",
            file=sys.stderr,
        )
        return fallback, PillowWriter(fps=fps)
    if suffix in ("", ".gif"):
        target = out_path if suffix == ".gif" else out_path.with_suffix(".gif")
        return target, PillowWriter(fps=fps)
    raise ValueError(f"Unsupported output format {out_path.suffix!r}; expected .gif or .mp4")


def _select_frame_indices(ticks: tuple[Tick, ...], stride: int | None, fps: int) -> list[int]:
    n = len(ticks)
    if n == 0:
        return []
    step = stride if stride is not None else (1 if fps >= 50 else (5 if n <= 600 else 10))
    selected = set(range(0, n, step))
    selected.add(n - 1)
    prev_phase: Phase | None = None
    for idx, frame in enumerate(ticks):
        phase = frame.arbiter.zones["Z1"].phase
        if prev_phase is not None and phase != prev_phase:
            selected.add(idx)
        prev_phase = phase
        if any(s.status in (Status.COLLIDED, Status.DEADLOCK, Status.TIMEOUT) for s in frame.agents):
            selected.add(idx)
    return sorted(selected)


def _obb_corners(box: OBB) -> np.ndarray:
    c, s = cos(box.yaw), sin(box.yaw)
    hl, hw = box.length / 2.0, box.width / 2.0
    dx_l, dy_l = hl * c, hl * s
    dx_w, dy_w = -hw * s, hw * c
    return np.array(
        [
            [box.cx + dx_l + dx_w, box.cy + dy_l + dy_w],
            [box.cx - dx_l + dx_w, box.cy - dy_l + dy_w],
            [box.cx - dx_l - dx_w, box.cy - dy_l - dy_w],
            [box.cx + dx_l - dx_w, box.cy + dy_l - dy_w],
        ],
        dtype=np.float64,
    )


def _draw_static_world(ax, world: World, extent: float) -> None:
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]", fontsize=8)
    ax.set_ylabel("y [m]", fontsize=8)
    ax.tick_params(labelsize=7)

    # Road surface: plaza + 4 arms.
    b, w, arm_len = world.b, world.w, world.A
    road_poly = Polygon(
        [(-b, -b), (b, -b), (b, b), (-b, b)],
        closed=True,
        facecolor="#e2e8f0",
        edgecolor="none",
        zorder=1,
    )
    ax.add_patch(road_poly)
    for arm in world.arms:
        dx, dy = OUTWARD[arm]
        lx, ly = -dy, dx
        arm_poly = Polygon(
            [
                (b * dx - w * lx, b * dy - w * ly),
                ((b + arm_len) * dx - w * lx, (b + arm_len) * dy - w * ly),
                ((b + arm_len) * dx + w * lx, (b + arm_len) * dy + w * ly),
                (b * dx + w * lx, b * dy + w * ly),
            ],
            closed=True,
            facecolor="#e2e8f0",
            edgecolor="none",
            zorder=1,
        )
        ax.add_patch(arm_poly)

        # Centerline separating inbound/outbound lanes.
        ax.plot(
            [b * dx, (b + arm_len) * dx],
            [b * dy, (b + arm_len) * dy],
            linestyle="--",
            linewidth=0.9,
            color="#94a3b8",
            zorder=2,
        )

        # Approach region outline.
        approach = np.array(world.approach_region(arm), dtype=np.float64)
        ax.add_patch(
            Polygon(
                approach,
                closed=True,
                facecolor="none",
                edgecolor="#64748b",
                linestyle=":",
                linewidth=0.9,
                zorder=2,
            )
        )

        # Arm label with clockwise priority rank outside the arm mouth.
        label_r = b + arm_len + 0.25
        ax.text(
            label_r * dx,
            label_r * dy,
            f"{arm} (r={world.rank(arm)})",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="#334155",
            zorder=5,
        )

    # Intersection walls.
    wall_segs = np.array(world.wall_segments, dtype=np.float64).reshape(-1, 2, 2)
    ax.add_collection(
        LineCollection(wall_segs, colors="#0f172a", linewidths=2.2, zorder=4)
    )

    # Asymmetric square landmark.
    lm_segs = np.array(world.landmark_segments, dtype=np.float64).reshape(-1, 2, 2)
    lm_verts = lm_segs[:, 0, :]
    ax.add_patch(
        Polygon(
            lm_verts,
            closed=True,
            facecolor="#f59e0b",
            edgecolor="#78350f",
            linewidth=1.5,
            zorder=5,
        )
    )
    ax.add_collection(
        LineCollection(lm_segs, colors="#78350f", linewidths=1.6, zorder=5)
    )
    lmx, lmy = world.landmark_center
    ax.text(
        lmx,
        lmy + (0.20 if lmy >= 0 else -0.20),
        "LM",
        ha="center",
        va="center",
        fontsize=7,
        fontweight="bold",
        color="#78350f",
        zorder=6,
    )

    # Stop lines across all 4 inbound lanes.
    stop_segs = np.array(
        [world.stop_line(arm) for arm in world.arms], dtype=np.float64
    ).reshape(-1, 2, 2)
    ax.add_collection(
        LineCollection(stop_segs, colors="#dc2626", linewidths=2.5, zorder=4)
    )


def render_episode(
    result: EpisodeResult,
    out: Path | str,
    *,
    agent: int | None = 0,
    fps: int = 15,
    stride: int | None = None,
    world: World | None = None,
    dpi: int = 90,
) -> Path:
    """Render an EpisodeResult as an animated GIF (or MP4 when ffmpeg is present)."""
    if fps < 1:
        raise ValueError(f"fps must be >= 1, got {fps}")
    if dpi < 30:
        raise ValueError(f"dpi must be >= 30, got {dpi}")
    if stride is not None and stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    world = world or World(result.scenario.quadrant)
    agent_ids = {spec.agent_id for spec in result.scenario.agents}
    if agent is not None and agent not in agent_ids:
        raise ValueError(f"agent {agent} not in scenario agents {sorted(agent_ids)}")

    out_path, writer = _resolve_writer(out, fps)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Scan full tick sequence before subsampling so collided obstacles persist across ticks.
    collided_at: dict[int, tuple[int, VehicleState]] = {}
    for frame in result.ticks:
        for step in frame.agents:
            if step.status == Status.COLLIDED and step.agent_id not in collided_at:
                collided_at[step.agent_id] = (frame.tick, step.next_state)

    frame_indices = _select_frame_indices(result.ticks, stride, fps)
    synthetic_static = len(frame_indices) == 0
    if synthetic_static:
        frame_indices = [0]

    fig = Figure(figsize=(6.6, 6.6), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.08, 0.06, 0.88, 0.83))
    extent = world.b + world.A + 0.55
    _draw_static_world(ax, world, extent)

    # Dynamic Z1 zone polygon and label.
    z1_patch = Polygon(world.z1, closed=True, linewidth=1.6, zorder=2)
    ax.add_patch(z1_patch)
    z1_label_y = -0.95 if world.landmark_center[1] > 0 else 0.95
    z1_text = ax.text(
        0.0,
        z1_label_y,
        "",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
        zorder=8,
    )

    # HUD title block at top of figure.
    hud_text = fig.text(
        0.5,
        0.95,
        "",
        ha="center",
        va="top",
        fontsize=8.2,
        family="monospace",
        color="#0f172a",
    )

    # LiDAR rays and hit dots for the selected agent.
    lidar_rays = LineCollection(np.empty((0, 2, 2), dtype=np.float64), linewidths=0.65, zorder=3)
    ax.add_collection(lidar_rays)
    lidar_hits = Line2D(
        [], [], linestyle="none", marker="o", markersize=1.8, color="#0e7490", zorder=5
    )
    ax.add_line(lidar_hits)
    laser_dot = Line2D(
        [], [], linestyle="none", marker="o", markersize=3.2, color="#0891b2", zorder=8
    )
    ax.add_line(laser_dot)

    # Pre-allocate per-agent artists.
    specs_by_id = {spec.agent_id: spec for spec in result.scenario.agents}
    agent_artists: dict[int, tuple[Polygon, Line2D, Line2D, object]] = {}
    for aid in sorted(specs_by_id):
        poly = Polygon(np.zeros((4, 2)), closed=True, linewidth=1.4, zorder=6)
        heading_line = Line2D([], [], linewidth=1.6, zorder=7)
        cross_mark = Line2D(
            [], [], linestyle="none", marker="x", markersize=7.0, markeredgewidth=2.0,
            color="#fef2f2", zorder=8,
        )
        label = ax.text(0.0, 0.0, "", ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=9)
        ax.add_patch(poly)
        ax.add_line(heading_line)
        ax.add_line(cross_mark)
        agent_artists[aid] = (poly, heading_line, cross_mark, label)

    def _update(pos: int) -> list:
        if synthetic_static:
            tick_num = 0
            arbiter: ArbiterSnapshot | None = None
            steps_by_id: dict[int, AgentStep] = {}
        else:
            frame = result.ticks[frame_indices[pos]]
            tick_num = frame.tick
            arbiter = frame.arbiter
            steps_by_id = {step.agent_id: step for step in frame.agents}

        zone = arbiter.zones["Z1"] if arbiter is not None else None
        phase = zone.phase if zone is not None else Phase.FREE
        holder = zone.holder if zone is not None else None
        gen = zone.gen if zone is not None else 0
        pending_ids = sorted(arbiter.pending) if arbiter is not None else []

        facecolor, edgecolor, alpha = _ZONE_STYLE[phase]
        z1_patch.set_facecolor(facecolor)
        z1_patch.set_edgecolor(edgecolor)
        z1_patch.set_alpha(alpha)

        holder_str = "-" if holder is None else str(holder)
        z1_text.set_text(f"Z1: {phase.value} | holder: {holder_str} | tick: {tick_num}")

        sim_t = tick_num * world.vehicle.dt
        admitted_str = "admitted" if result.admitted else "REJECTED"
        hud_text.set_text(
            f"seed={result.scenario.episode_seed} q={result.scenario.quadrant} "
            f"tick={tick_num} (t={sim_t:.2f}s) | {admitted_str}\n"
            f"Z1={phase.value}(gen={gen}, holder={holder_str}) pending={pending_ids} "
            f"lidar_agent={agent}"
        )

        # Update LiDAR rays for the selected agent.
        selected_step = steps_by_id.get(agent) if agent is not None else None
        if selected_step is not None and selected_step.status == Status.ACTIVE:
            ego_pose = Pose(selected_step.state.x, selected_step.state.y, selected_step.state.theta)
            origin = world.laser_pose(ego_pose)
            scan = selected_step.scan360
            angles = origin.theta + _RAY_ANGLES
            dx = np.cos(angles)
            dy = np.sin(angles)
            end_x = origin.x + scan * dx
            end_y = origin.y + scan * dy

            segs = np.empty((len(scan), 2, 2), dtype=np.float64)
            segs[:, 0, 0] = origin.x
            segs[:, 0, 1] = origin.y
            segs[:, 1, 0] = end_x
            segs[:, 1, 1] = end_y

            hit_mask = scan < (world.r_max - 1e-6)
            colors = np.empty((len(scan), 4), dtype=np.float64)
            colors[hit_mask] = (0.03, 0.57, 0.70, 0.35)
            colors[~hit_mask] = (0.03, 0.57, 0.70, 0.08)

            lidar_rays.set_segments(segs)
            lidar_rays.set_color(colors)
            lidar_hits.set_data(end_x[hit_mask], end_y[hit_mask])
            laser_dot.set_data([origin.x], [origin.y])
        else:
            lidar_rays.set_segments(np.empty((0, 2, 2), dtype=np.float64))
            lidar_hits.set_data([], [])
            laser_dot.set_data([], [])

        # Update each agent's oriented footprint, direction marker, and label.
        for aid, (poly, heading_line, cross_mark, label) in agent_artists.items():
            pose: Pose | None = None
            status = Status.ACTIVE
            if synthetic_static:
                pose = specs_by_id[aid].start_pose(world)
            elif aid in steps_by_id:
                step = steps_by_id[aid]
                status = step.status
                st = step.state if status == Status.ACTIVE else step.next_state
                pose = Pose(st.x, st.y, st.theta)
            elif aid in collided_at and collided_at[aid][0] < tick_num:
                col_state = collided_at[aid][1]
                pose = Pose(col_state.x, col_state.y, col_state.theta)
                status = Status.COLLIDED

            if pose is None:
                poly.set_visible(False)
                heading_line.set_visible(False)
                cross_mark.set_visible(False)
                label.set_visible(False)
                continue

            poly.set_visible(True)
            heading_line.set_visible(True)
            label.set_visible(True)

            box = footprint_from_base(pose, world.vehicle)
            poly.set_xy(_obb_corners(box))

            if status == Status.ACTIVE:
                fill = "#0284c7" if aid == agent else "#3b82f6"
                waiting = sim_t < specs_by_id[aid].start_delay
                poly.set_alpha(0.55 if waiting else 0.88)
            else:
                fill = _STATUS_FILL[status]
                poly.set_alpha(0.92)

            if holder == aid and status == Status.ACTIVE:
                poly.set_edgecolor("#15803d")
                poly.set_linewidth(2.3)
            elif aid == agent:
                poly.set_edgecolor("#0f172a")
                poly.set_linewidth(1.8)
            else:
                poly.set_edgecolor("#1e293b")
                poly.set_linewidth(1.2)
            poly.set_facecolor(fill)

            # Direction marker: chassis center through front bar extending +0.08 m ahead.
            c, s = cos(box.yaw), sin(box.yaw)
            nose_len = box.length / 2.0 + 0.08
            heading_line.set_data([box.cx, box.cx + nose_len * c], [box.cy, box.cy + nose_len * s])
            heading_line.set_color("#0f172a" if status == Status.ACTIVE else "#fef2f2")

            if status == Status.COLLIDED:
                cross_mark.set_data([box.cx], [box.cy])
                cross_mark.set_visible(True)
            else:
                cross_mark.set_visible(False)

            spec = specs_by_id[aid]
            label.set_position((box.cx, box.cy))
            label.set_text(f"{aid}:{spec.maneuver}{_STATUS_TAG[status]}")
            label.set_color("#ffffff")

        return []

    anim = FuncAnimation(
        fig,
        _update,
        frames=len(frame_indices),
        interval=max(1, round(1000 / fps)),
        blit=False,
        repeat=False,
    )
    anim.save(str(out_path), writer=writer, dpi=dpi)
    return out_path


def render_seed(
    seed: int,
    out: Path | str,
    *,
    n_agents: int = 4,
    agent: int | None = 0,
    fps: int = 15,
    stride: int | None = None,
    policy_fn: PolicyFn | None = None,
    dpi: int = 90,
) -> Path:
    """Sample a scenario from seed, simulate it, and render the animation."""
    if n_agents < 1:
        raise ValueError(f"n_agents must be >= 1, got {n_agents}")
    scenario = sample_scenario(seed, n_agents)
    result = run_episode(scenario, policy_fn=policy_fn)
    return render_episode(
        result,
        out,
        agent=agent,
        fps=fps,
        stride=stride,
        dpi=dpi,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sim2d.viz",
        description="Render a SIM-1 episode animation (.gif or .mp4) from a scenario seed.",
    )
    parser.add_argument("--seed", required=True, type=int, help="Scenario seed (e.g. 1000001)")
    parser.add_argument("--out", required=True, type=Path, help="Output .gif or .mp4 path")
    parser.add_argument("--n-agents", default=4, type=int, help="Number of agents (default: 4)")
    parser.add_argument("--agent", default=0, type=int, help="Agent ID for LiDAR rays (default: 0)")
    parser.add_argument("--fps", default=15, type=int, help="Animation FPS (default: 15)")
    parser.add_argument("--stride", default=None, type=int, help="Tick sampling stride (optional)")
    args = parser.parse_args(argv)

    render_seed(
        args.seed,
        args.out,
        n_agents=args.n_agents,
        agent=args.agent,
        fps=args.fps,
        stride=args.stride,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
