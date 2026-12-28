"""Read a ROS 2 Humble SQLite3 recording into the ODOM-1 observation contract."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path
import json
import math
import sqlite3

import numpy as np
import yaml

from . import rosbag_cdr as cdr
from .dataset import Intervals, Rejection, SCAN_THRESHOLD, SCHEMA_VERSION
from .operator import IntervalOperator, Stream, align, base_pose, rotate
from .plant import IMU_NS, TICK_NS


TOPICS = {
    "/imu/data": cdr.IMU, "/imu/linear_accel": cdr.LIA, "/talos/cmd_applied": cdr.COMMAND,
    "/scan": cdr.SCAN, "/tf_static": cdr.TF,
}
DEPENDENT_TOPICS = {"/talos/odom_est", "/talos/odom", "/odom", "/odometry/filtered", "/tf", "/tf_static"}


@dataclass(frozen=True)
class BagConfig:
    split: str
    session_id: str
    battery_id: str
    surface_id: str
    clock_domain: str
    tick_origin_ns: int
    end_ns: int
    reference_topic: str
    quality_topic: str
    reference_source: str
    reference_frame: str
    pose_frame: str
    lidar_frame: str
    max_scan_gap_ns: int
    scan_schedule_ns: tuple[int, ...] = ()
    quality_status: str = "independent_lidar_scan_matching"
    quality_key: str = "score"
    quality_sequence_key: str = "scan_sequence"

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.split, self.session_id, self.battery_id, self.surface_id, self.clock_domain,
            self.quality_status, self.quality_key, self.quality_sequence_key, self.reference_source,
            self.reference_frame, self.pose_frame, self.lidar_frame,
        )):
            raise ValueError("ODOM-1 requires explicit session, source, clock and frame declarations")
        topics = (self.reference_topic, self.quality_topic)
        if (len(set(topics)) != 2 or any(not isinstance(topic, str) or not topic.startswith("/")
                or topic in TOPICS or topic in DEPENDENT_TOPICS
                or topic.startswith("/talos/odom_est/") for topic in topics)
                or self.reference_source != "independent_lidar_scan_matching"
                or self.quality_key == self.quality_sequence_key):
            raise ValueError("Expected distinct topics from an independent LiDAR scan matcher")
        if (self.lidar_frame == "base_link" or self.reference_frame in {"base_link", self.lidar_frame}
                or self.pose_frame not in {"base_link", self.lidar_frame}):
            raise ValueError("Ambiguous LiDAR reference or pose frame")
        if (any(type(value) is not int for value in (self.tick_origin_ns, self.end_ns, self.max_scan_gap_ns))
                or not 0 <= self.tick_origin_ns < self.end_ns
                or (self.end_ns - self.tick_origin_ns) % TICK_NS or self.max_scan_gap_ns <= 0):
            raise ValueError("Expected a complete 50 Hz clock range and a positive scan gap threshold")
        schedule = self.scan_schedule_ns
        if (any(type(stamp) is not int or not self.tick_origin_ns <= stamp <= self.end_ns for stamp in schedule)
                or tuple(schedule) != tuple(sorted(set(schedule)))):
            raise ValueError("Expected an ordered scan schedule inside the analysis clock")


@dataclass(frozen=True)
class BagResult:
    metadata: dict
    observed: dict
    intervals: Intervals


class BagGateError(ValueError):
    """The recording cannot be used for fitting or evaluation."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class Message:
    stamp: int | None
    frame: str | None
    value: object
    receipt: int


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read(directory, expected):
    info_path = directory / "metadata.yaml"
    if not info_path.is_file() or info_path.is_symlink():
        raise ValueError("Expected a self-contained rosbag2 metadata.yaml")
    info_bytes = info_path.read_bytes()
    info = yaml.safe_load(info_bytes)["rosbag2_bagfile_information"]
    names = info["relative_file_paths"]
    if (info["storage_identifier"] != "sqlite3" or info.get("compression_mode", "") not in ("", "none")
            or info.get("compression_format", "") or not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name.endswith(".db3") or Path(name).name != name
                   for name in names) or len(set(names)) != len(names)):
        raise ValueError("Expected uncompressed, self-contained SQLite3 .db3 segments")
    metadata = {}
    counts = {}
    for entry in info["topics_with_message_count"]:
        topic = entry["topic_metadata"]
        name = topic["name"]
        if name in metadata:
            raise ValueError(f"Ambiguous rosbag2 topic {name}")
        metadata[name] = (topic["type"], topic["serialization_format"])
        counts[name] = entry["message_count"]
    if any(metadata.get(name) != (kind, "cdr") for name, kind in expected.items()):
        raise ValueError("Missing or incompatible required rosbag2 topics")
    messages = {name: [] for name in expected}
    digests = {info_path.name: _digest(info_path)}
    if info_path.read_bytes() != info_bytes:
        raise ValueError("rosbag2 metadata changed while reading")
    found = Counter()
    for name in names:
        path = directory / name
        if (not path.is_file() or path.is_symlink()
                or any(path.with_name(name + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))):
            raise ValueError(f"Expected a finalized self-contained SQLite3 file for {name}")
        digests[name] = _digest(path)
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            topics = {}
            for key, topic, kind, fmt in db.execute("SELECT id, name, type, serialization_format FROM topics"):
                if metadata.get(topic) != (kind, fmt) or topic in topics.values():
                    raise ValueError(f"SQLite3 topic declaration differs from metadata for {topic}")
                topics[key] = topic
            for key, count in db.execute("SELECT topic_id, COUNT(*) FROM messages GROUP BY topic_id"):
                found[topics[key]] += count
            selected = [key for key, topic in topics.items() if topic in expected]
            placeholders = ",".join("?" for _ in selected)
            query = f"SELECT topic_id, timestamp, data FROM messages WHERE topic_id IN ({placeholders}) ORDER BY id"
            for key, receipt, data in db.execute(query, selected):
                topic = topics[key]
                try:
                    if type(receipt) is not int or receipt < 0:
                        raise ValueError("Invalid SQLite3 receipt timestamp")
                    stamp, frame, value = cdr.decode(expected[topic], data)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{name}, {topic}, receipt {receipt}: {error}") from error
                messages[topic].append(Message(stamp, frame, value, receipt))
        if _digest(path) != digests[name]:
            raise ValueError(f"SQLite3 file changed while reading {name}")
    if found != Counter(counts) or sum(found.values()) != info["message_count"]:
        raise ValueError("SQLite3 message counts differ from metadata.yaml")
    return messages, digests


def _check_clocks(messages):
    issues = {}
    for topic, rows in messages.items():
        events = []
        for before, after in zip(rows, rows[1:]):
            if after.stamp <= before.stamp or after.receipt < before.receipt:
                events.append({
                    "previous_acquisition_ns": before.stamp, "acquisition_ns": after.stamp,
                    "previous_receipt_ns": before.receipt, "receipt_ns": after.receipt,
                })
        issues[topic] = events
    if any(issues.values()):
        raise BagGateError("Clock discontinuity or duplicate acquisition stamp in rosbag2", issues)
    return issues


def _grid(name, rows, time, *, lidar=False, width=0):
    acquisition = np.full(len(time), -1, dtype=np.int64)
    receipt = acquisition.copy()
    values = np.full((len(time), width), np.nan)
    slots = {stamp: index for index, stamp in enumerate(time)}
    for row in rows:
        index = slots.get(row.stamp)
        if index is None:
            continue
        acquisition[index], receipt[index] = row.stamp, row.receipt
        if width:
            values[index] = row.value
    record = {
        f"{name}_acquisition_ns": acquisition, f"{name}_receipt_ns": receipt,
        f"{name}_sequence": np.arange(len(time), dtype=np.int64),
        f"{name}_lost": acquisition == -1, f"{name}_discontinuity": np.zeros(len(time), dtype=bool),
    }
    if lidar:
        record[f"{name}_scheduled_ns"] = time
    elif width:
        record[name] = values
    return record


def _imu_gate(observed, expected):
    # The origin packet supplies initial yaw. Packet loss uses the scored (origin, end] lattice.
    imu = observed["imu_lost"][1:]
    lia = observed["lia_lost"][1:]
    diagnostics = {
        "expected_pairs": expected,
        "missing_imu": int(imu.sum()), "missing_lia": int(lia.sum()),
        "missing_pairs": int((imu | lia).sum()),
        "imu_sequence_gaps": observed["imu_sequence"][1:][imu].tolist(),
        "lia_sequence_gaps": observed["lia_sequence"][1:][lia].tolist(),
    }
    diagnostics["pair_loss_fraction"] = diagnostics["missing_pairs"] / expected
    diagnostics["pass"] = 100 * diagnostics["missing_pairs"] < expected
    if not diagnostics["pass"]:
        raise BagGateError("IMU-2 requires strictly less than 1% paired packet loss", diagnostics)
    return diagnostics


def _yaw(q, *, planar):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or abs(norm - 1) > 1e-6:
        raise ValueError("Expected a normalized ROS orientation")
    x, y, z, w = q / norm
    if planar and max(abs(x), abs(y)) > 1e-6:
        raise ValueError("Expected a planar ROS orientation")
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _transforms(rows, config):
    paths = {}
    raw = []
    for row in rows:
        for stamp, parent, child, xyz, q in row.value:
            transform = (parent, xyz, q)
            if (not parent or not child or child == parent
                    or not np.isfinite(xyz).all() or paths.get(child, transform) != transform):
                raise ValueError("Ambiguous /tf_static parent or transform")
            _yaw(q, planar=False)
            paths[child] = transform
            raw.append(dict(acquisition_ns=stamp, receipt_ns=row.receipt, parent=parent, child=child,
                            xyz=list(xyz), xyzw=list(q)))
    if not raw:
        raise ValueError("Expected /tf_static evidence")
    for child in paths:
        visited = set()
        parent = child
        while parent in paths:
            if parent in visited:
                raise ValueError("Cycle in /tf_static")
            visited.add(parent)
            parent = paths[parent][0]
        if (config.reference_frame in visited | {parent}
                and {config.lidar_frame, "base_link"} & (visited | {parent})):
            raise ValueError("Dependent reference frame in /tf_static")
    if config.pose_frame == "base_link":
        return raw, None
    child = config.lidar_frame
    offset = np.zeros(2)
    yaw = 0.0
    while child != "base_link":
        if child not in paths:
            raise ValueError("Missing /tf_static path from base_link to LiDAR")
        child, xyz, q = paths[child]
        angle = _yaw(q, planar=True)
        offset = np.array(xyz[:2]) + rotate(angle, offset)
        yaw += angle
    return raw, [*offset.tolist(), yaw]


def _quality(row, config):
    matching = [(level, values) for level, name, values in row.value if name == config.quality_status]
    if len(matching) != 1 or row.frame not in ("", config.reference_frame, config.lidar_frame):
        raise ValueError("Ambiguous scan quality source or frame")
    level, values = matching[0]
    fields = dict(values)
    if len(fields) != len(values) or config.quality_key not in fields:
        raise ValueError("Expected a unique configured LiDAR quality score")
    score = float(fields[config.quality_key])
    seq = fields.get(config.quality_sequence_key)
    if (not math.isfinite(score) or not 0 <= score <= 1 or level not in (0, 1, 2, 3)
            or (seq is not None and (not seq.isascii() or not seq.isdecimal() or int(seq) > 2**63 - 1))):
        raise ValueError("Invalid LiDAR score or scan sequence")
    return score, int(seq) if seq is not None else -1, level


def _scans(out, config, raw, poses, qualities, extrinsic):
    for row in raw:
        if row.frame != config.lidar_frame:
            raise ValueError("Ambiguous /scan frame")
    for row in poses:
        if row.frame != config.reference_frame or row.value[0] != config.pose_frame:
            raise ValueError("Ambiguous or inconsistent LiDAR odometry frames")
    positions = {row.stamp: row for row in poses}
    quality = {row.stamp: (row, _quality(row, config)) for row in qualities}
    recorded = {row.stamp for row in raw} | positions.keys() | quality.keys()
    actual = {stamp for stamp in recorded if config.tick_origin_ns <= stamp <= config.end_ns}
    if config.scan_schedule_ns and not actual <= set(config.scan_schedule_ns):
        raise ValueError("Unexpected acquisition stamp outside the configured scan schedule")
    time = np.array(config.scan_schedule_ns or sorted(actual), dtype=np.int64)
    if len(time) < 2:
        raise ValueError("Expected at least two scan identities inside the analysis clock")
    out.update(_grid("scan", raw, time, lidar=True))
    out["scan_pose"] = np.full((len(time), 3), np.nan)
    out["scan_score"] = np.full(len(time), np.nan)
    out["scan_source_sequence"] = np.full(len(time), -1, dtype=np.int64)
    out["scan_quality_level"] = np.full(len(time), -1, dtype=np.int64)
    for name in ("pose", "quality"):
        out[f"scan_{name}_acquisition_ns"] = np.full(len(time), -1, dtype=np.int64)
        out[f"scan_{name}_receipt_ns"] = np.full(len(time), -1, dtype=np.int64)
    reasons = np.zeros(len(time), dtype=np.uint8)
    reasons[out["scan_lost"]] |= int(Rejection.MISSING_SCAN)
    for index, stamp in enumerate(time):
        row = positions.get(stamp)
        if row is not None:
            _, xyz, q = row.value
            out["scan_pose_acquisition_ns"][index], out["scan_pose_receipt_ns"][index] = row.stamp, row.receipt
            try:
                out["scan_pose"][index] = (*xyz[:2], _yaw(q, planar=True))
            except ValueError:
                pass
        if stamp in quality:
            record, (score, seq, level) = quality[stamp]
            out["scan_score"][index], out["scan_source_sequence"][index] = score, seq
            out["scan_quality_level"][index] = level
            out["scan_quality_acquisition_ns"][index] = record.stamp
            out["scan_quality_receipt_ns"][index] = record.receipt
    exists = ~out["scan_lost"]
    reasons[exists & ~np.isfinite(out["scan_pose"]).all(axis=1)] |= int(Rejection.INVALID_POSE)
    reasons[exists & (~np.isfinite(out["scan_score"]) | (out["scan_score"] < SCAN_THRESHOLD)
                      | (out["scan_quality_level"] >= 2))] |= int(Rejection.LOW_SCORE)
    seq = out["scan_source_sequence"]
    has_quality = out["scan_quality_acquisition_ns"] >= 0
    if np.any(seq >= 0) and np.any(seq[has_quality] < 0):
        raise ValueError("Scan sequence is present only for part of the quality stream")
    known = np.flatnonzero(seq >= 0)
    if not config.scan_schedule_ns and len(known) < 2:
        raise ValueError("Missing or ambiguous scan identity: provide an acquisition schedule or source sequence")
    if np.any(seq[known[1:]] <= seq[known[:-1]]):
        raise BagGateError("LiDAR sequence discontinuity", {"source_sequences": seq[known].tolist()})
    gap = np.diff(time) > config.max_scan_gap_ns
    sequence_gaps = []
    for left, right in zip(known, known[1:]):
        missing = int(seq[right]) - int(seq[left]) - (int(right) - int(left))
        if missing > 0:
            gap[left:right] = True
            sequence_gaps.append({"after": int(seq[left]), "before": int(seq[right]), "unobserved": missing})
        elif missing < 0:
            raise ValueError("LiDAR sequence and recorded scan identities disagree")
    out["scan_degraded"] = exists & ((reasons & int(Rejection.LOW_SCORE)) != 0)
    out["scan_gap_after"] = np.r_[gap, False]
    pose = base_pose(out["scan_pose"], frame="laser" if extrinsic is not None else "base_link", extrinsic=extrinsic)
    out["scan_base_pose"] = pose
    interval_reasons = reasons[:-1] | reasons[1:]
    interval_reasons[gap] |= int(Rejection.MISSING_SCAN)
    return time, pose, interval_reasons, sequence_gaps


def _intervals(ticks, time, pose, reasons):
    full = IntervalOperator.from_times(ticks.time_ns, ticks.yaw, time[:-1], time[1:])
    start_ticks = np.searchsorted(ticks.time_ns, time[:-1], side="right") - 1
    orientation = np.isfinite(ticks.yaw[start_ticks]) & np.logical_and.reduceat(
        np.isfinite(ticks.yaw[full.ticks]), full.first)
    windows = np.logical_and.reduceat(ticks.window_valid[full.ticks], full.first)
    steady = np.logical_and.reduceat(ticks.steady[full.ticks], full.first)
    reasons[~orientation] |= int(Rejection.INVALID_ORIENTATION)
    reasons[~windows] |= int(Rejection.INVALID_WINDOW)
    left = np.flatnonzero(reasons == 0)
    operator = IntervalOperator.from_times(ticks.time_ns, ticks.yaw, time[left], time[left + 1])
    target = rotate(-pose[left, 2], pose[left + 1, :2] - pose[left, :2])
    return Intervals(ticks, np.arange(len(time) - 1), reasons, steady, target, operator)


def ingest_rosbag2(directory, config):
    """Decode and align a finalized bag. A failing clock or IMU-2 gate raises BagGateError."""
    expected = TOPICS | {config.reference_topic: cdr.ODOM, config.quality_topic: cdr.QUALITY}
    messages, digests = _read(Path(directory), expected)
    static = messages.pop("/tf_static")
    clock = _check_clocks(messages)
    transforms, extrinsic = _transforms(static, config)
    time = np.arange(config.tick_origin_ns, config.end_ns + 1, TICK_NS, dtype=np.int64)
    imu_time = np.arange(config.tick_origin_ns, config.end_ns + 1, IMU_NS, dtype=np.int64)
    observed = {"tick_time_ns": time}
    streams = []
    for name, topic, grid, width in (
        ("command", "/talos/cmd_applied", time[:-1], 2),
        ("imu", "/imu/data", imu_time, 5),
        ("lia", "/imu/linear_accel", imu_time, 2),
    ):
        rows = messages[topic]
        frames = {"base_link", ""} if name == "command" else {"base_link"}
        if any(row.frame not in frames for row in rows):
            raise ValueError(f"Expected body-frame data on {topic}")
        if name == "command":
            # Preserve exact acquisition stamps. Commands may arrive between ticks.
            command_time = np.array([row.stamp for row in rows if row.stamp < time[-1]], dtype=np.int64)
            if not len(command_time) or command_time[0] > time[0]:
                raise ValueError("Expected an applied command effective at clock origin")
            grid = command_time
        elif any(time[0] <= row.stamp <= time[-1] and (row.stamp - time[0]) % IMU_NS for row in rows):
            raise BagGateError(f"Acquisition discontinuity off the 100 Hz lattice on {topic}", {
                "off_lattice_ns": [row.stamp for row in rows if time[0] <= row.stamp <= time[-1]
                                   and (row.stamp - time[0]) % IMU_NS],
            })
        observed.update(_grid(name, rows, grid, width=width))
        present = ~observed[f"{name}_lost"]
        values = observed[name][present]
        valid = np.isfinite(values).all(axis=1)
        if name == "imu":
            norm = np.linalg.norm(values[:, 1:], axis=1)
            normalized = np.isfinite(norm) & (np.abs(norm - 1) <= 1e-6)
            values[normalized, 1:] /= norm[normalized, None]
            values[~normalized, 1:] = np.nan
        streams.append(Stream(grid[present], values, valid))
    gate = _imu_gate(observed, len(imu_time) - 1)
    ticks = align(time, *streams)
    scan_time, poses, reasons, scan_gaps = _scans(
        observed, config, messages["/scan"], messages[config.reference_topic], messages[config.quality_topic], extrinsic
    )
    metadata = {
        "version": SCHEMA_VERSION, "configuration": asdict(config), "tf_static": transforms,
        "reference_compensation": "sensor_origin" if extrinsic is not None else "base_link_bypass",
        "extrinsic_x_y_yaw": extrinsic, "source_sha256": digests, "imu_2": gate,
        "clock_discontinuities": clock, "scan_sequence_gaps": scan_gaps,
        "sequence_definition": "IMU lattice slots, observed command order and configured or recorded scan order",
    }
    return BagResult(metadata, observed, _intervals(ticks, scan_time, poses, reasons))


def write_odom1(result, destination):
    """Write reusable NumPy observations and a versioned digest-bearing manifest."""
    destination = Path(destination)
    destination.mkdir()
    observations = destination / "observed.npz"
    manifest = destination / "metadata.json"
    try:
        np.savez_compressed(observations, **result.observed)
        metadata = result.metadata | {"artifact_sha256": {observations.name: _digest(observations)}}
        manifest.write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError):
        observations.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
        destination.rmdir()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("configuration", type=Path, help="YAML mapping of BagConfig fields")
    parser.add_argument("output", type=Path, help="New ODOM-1 observation directory")
    args = parser.parse_args()
    try:
        config = BagConfig(**yaml.safe_load(args.configuration.read_text(encoding="utf-8")))
        write_odom1(ingest_rosbag2(args.bag, config), args.output)
    except BagGateError as error:
        parser.exit(1, f"{error}\n{json.dumps(error.diagnostics, sort_keys=True)}\n")
    except (OSError, ValueError, sqlite3.Error, yaml.YAMLError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
