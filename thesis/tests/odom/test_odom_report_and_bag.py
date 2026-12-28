"""CCR09-05 synthetic Humble bag and report regression fixtures."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import struct

import numpy as np
import pytest
import yaml

from ml.odom.dataset import Rejection, SCHEMA_VERSION
from ml.odom.operator import IntervalOperator, laser_pose
from ml.odom.plant import H_SECONDS
from ml.odom.rosbag import BagConfig, BagGateError, TOPICS, ingest_rosbag2, write_odom1
from ml.odom import rosbag_cdr as cdr


MS = 1_000_000
ORIGIN = 3_000 * MS
END = ORIGIN + 2_000 * MS
EXTRINSIC = (0.120, -0.025, 0.37)
REFERENCE = "/scan_matcher/lidar_odometry"
QUALITY = "/scan_matcher/quality"
REGULAR = (400, 500, 600, 700)
IRREGULAR = (405, 513, 618, 714, 819, 926, 1031)


class Wire:
    """Independent fixture writer for ROS field order and CDR alignment."""

    def __init__(self, *, big_endian=False):
        self.body = bytearray()
        self.order = ">" if big_endian else "<"

    def put(self, code, *values):
        size = struct.calcsize(code)
        self.body.extend(b"\0" * (-len(self.body) % size))
        self.body.extend(struct.pack(f"{self.order}{len(values)}{code}", *values))

    def string(self, value):
        value = value.encode() + b"\0"
        self.put("I", len(value))
        self.body.extend(value)

    def header(self, t, frame):
        sec, nsec = divmod(t, 1_000_000_000)
        self.put("i", sec)
        self.put("I", nsec)
        self.string(frame)

    def make(self):
        return (b"\x00\x01" if self.order == "<" else b"\x00\x00") + b"\0\0" + self.body


def _quaternion(yaw):
    return 0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)


def _body(ms):
    return (0.0007 * ms, 0.0002 * ms, 0.0003 * ms)


def _message(kind, stamp, frame, value):
    w = Wire(big_endian=kind == cdr.TF)
    if kind != cdr.TF:
        w.header(stamp, frame)
    if kind == cdr.COMMAND:
        w.put("f", value[1], 0.0, value[0], 0.0, 0.0)
    elif kind == cdr.IMU:
        w.put("d", *_quaternion(value))
        w.put("d", *([0.0] * 9))
        w.put("d", 0.0, 0.0, 0.3)
        w.put("d", *([0.0] * 9), 91.0, 92.0, 0.0, *([0.0] * 9))
    elif kind == cdr.LIA:
        w.put("d", 0.2, -0.1, 0.0)
    elif kind == cdr.SCAN:
        w.put("f", -0.1, 0.1, 0.1, 0.01, 0.1, 0.05, 8.0)
        w.put("I", 3)
        w.put("f", 0.7, 0.8, 0.9)
        w.put("I", 0)
    elif kind == cdr.TF:
        w.put("I", len(value))
        for parent, child, (x, y, yaw) in value:
            w.header(stamp, parent)
            w.string(child)
            w.put("d", x, y, 0.17)
            w.put("d", *_quaternion(yaw))
    elif kind == cdr.ODOM:
        child, (x, y, yaw) = value
        w.string(child)
        w.put("d", x, y, 0.0, *_quaternion(yaw), *([0.0] * (36 + 6 + 36)))
    else:
        sequence, score = value
        w.put("I", 1)
        w.put("B", 0)
        w.string("independent_lidar_scan_matching")
        w.string("Synthetic reference quality")
        w.string("fixture")
        w.put("I", 1 + (sequence is not None))
        w.string("score")
        w.string(str(score))
        if sequence is not None:
            w.string("scan_sequence")
            w.string(str(sequence))
    return w.make()


def _bag(directory, *, scans=IRREGULAR, missing=(), low_score=(), absent=(), missing_imu=(), missing_lia=(),
         reset=False, frame="laser", transforms=None, extrinsic=EXTRINSIC, schedule=False, sequence=True):
    directory.mkdir()
    types = TOPICS | {REFERENCE: cdr.ODOM, QUALITY: cdr.QUALITY}
    frames = ("base_link", "laser")
    config = BagConfig("validation", "synthetic-01", "battery-01", "surface-01", "fixture_monotonic_ns",
                       ORIGIN, END, REFERENCE, QUALITY, "independent_lidar_scan_matching", "lidar_odom",
                       frame if frame in frames else "laser", "laser", 170 * MS,
                       tuple(ORIGIN + ms * MS for ms in scans) if schedule else ())
    rows = []
    counts = dict.fromkeys(types, 0)

    def record(topic, ms, frame, value, *, lag=1):
        stamp = ORIGIN + ms * MS
        rows.append((topic, stamp + lag * MS, _message(types[topic], stamp, frame, value)))
        counts[topic] += 1

    for offset in range(0, 2001, 10):
        if offset not in missing_imu:
            record("/imu/data", offset - (20 if reset and offset == 800 else 0),
                   "base_link", 0.0003 * offset, lag=23 if reset and offset == 800 else 3)
        if offset not in missing_lia:
            record("/imu/linear_accel", offset, "base_link", None, lag=6)
        if offset % 20 == 0:
            record("/talos/cmd_applied", offset, "base_link", (0.4, 0.1))
    transforms = [("base_link", "laser", extrinsic)] if transforms is None else transforms
    record("/tf_static", 0, None, transforms)
    for index, ms in enumerate(scans):
        if index in absent:
            continue
        if index not in missing:
            record("/scan", ms, "laser", None, lag=8)
        pose = laser_pose(np.array(_body(ms)), extrinsic) if frame == "laser" else _body(ms)
        record(REFERENCE, ms, "lidar_odom", (frame, pose), lag=30)
        record(QUALITY, ms, "lidar_odom", (index if sequence else None, 0.69 if index in low_score else 0.95), lag=35)
    topic_ids = {name: index for index, name in enumerate(types, 1)}
    db_path = directory / "fixture_0.db3"
    with sqlite3.connect(db_path) as db:
        db.executescript("""
            CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL,
                                serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL,
                                  timestamp INTEGER NOT NULL, data BLOB NOT NULL);
            CREATE INDEX timestamp_idx ON messages (timestamp ASC);
        """)
        db.executemany("INSERT INTO topics VALUES (?, ?, ?, 'cdr', '')",
                       [(topic_ids[name], name, kind) for name, kind in types.items()])
        db.executemany("INSERT INTO messages(topic_id, timestamp, data) VALUES (?, ?, ?)",
                       ((topic_ids[name], receipt, data) for name, receipt, data in sorted(rows, key=lambda row: row[1])))
    info = {
        "version": 5, "storage_identifier": "sqlite3", "duration": {"nanoseconds": 2_006 * MS},
        "starting_time": {"nanoseconds_since_epoch": ORIGIN + MS}, "message_count": len(rows),
        "relative_file_paths": [db_path.name], "compression_format": "", "compression_mode": "",
        "topics_with_message_count": [
            {"topic_metadata": {"name": name, "type": kind, "serialization_format": "cdr",
                                "offered_qos_profiles": ""}, "message_count": counts[name]}
            for name, kind in types.items()
        ],
    }
    (directory / "metadata.yaml").write_text(yaml.safe_dump({"rosbag2_bagfile_information": info}))
    return config


def verify_bag_fixtures(directory):
    """Exercise the same fixtures under pytest and the read-only G10 audit."""
    path = directory / "irregular"
    config = _bag(path, missing=(2,), absent=(4,), low_score=(6,), schedule=True)
    bag = ingest_rosbag2(path, config)
    out = bag.observed
    assert bag.metadata["version"] == SCHEMA_VERSION == "odom-1/1"
    assert bag.metadata["configuration"]["session_id"] == "synthetic-01"
    assert bag.metadata["imu_2"]["pass"] and bag.metadata["imu_2"]["pair_loss_fraction"] == 0.0
    assert bag.metadata["source_sha256"] == {
        name: sha256((path / name).read_bytes()).hexdigest() for name in ("metadata.yaml", "fixture_0.db3")
    }
    assert out["scan_lost"].tolist() == [False, False, True, False, True, False, False]
    assert out["scan_receipt_ns"][0] - out["scan_acquisition_ns"][0] == 8 * MS
    assert out["scan_pose_receipt_ns"][0] - out["scan_pose_acquisition_ns"][0] == 30 * MS
    assert out["scan_quality_receipt_ns"][0] - out["scan_quality_acquisition_ns"][0] == 35 * MS
    assert out["imu_receipt_ns"][1] - out["imu_acquisition_ns"][1] == 3 * MS
    np.testing.assert_allclose(bag.intervals.ticks.samples[1], [0.4, 0.1, 0.2, -0.1, 0.3], atol=1e-8)
    np.testing.assert_allclose(out["scan_base_pose"][0], _body(IRREGULAR[0]), atol=2e-16)
    assert np.flatnonzero(bag.intervals.reasons == 0).tolist() == [0]
    assert np.all(bag.intervals.reasons[1:5] & Rejection.MISSING_SCAN)
    assert bag.intervals.reasons[5] & Rejection.LOW_SCORE

    online = bag.intervals.operator
    np.testing.assert_array_equal(online.weights_s, np.array([15, 20, 20, 20, 20, 13]) / 1000)
    ticks = bag.intervals.ticks
    assert online.ticks.tolist() == [21, 22, 23, 24, 25, 26]
    velocity = ticks.nominal.copy()
    velocity[:, 1] = -0.2
    displacement = np.zeros(2)
    design = np.zeros((2, 102))
    for tick in range(21, 27):
        left = max(ticks.time_ns[tick - 1], ORIGIN + 405 * MS)
        right = min(ticks.time_ns[tick], ORIGIN + 513 * MS)
        yaw = ticks.yaw[tick] - ticks.yaw[20]
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        weight = (right - left) / 1e9
        displacement += weight * (rotation @ velocity[tick])
        design += weight * np.kron(np.r_[ticks.windows[tick], 1], rotation)
    design /= 0.108
    displacement_error = float(np.max(np.abs(online.displacement(velocity)[0] - displacement)))
    design_error = float(np.max(np.abs(online.design(ticks.windows, np.zeros(50), np.ones(50))[0] - design)))
    assert max(displacement_error, design_error) <= 1e-15

    path = directory / "aligned"
    config = _bag(path, scans=REGULAR, frame="base_link", extrinsic=(0.120, 0.0, np.pi))
    aligned = ingest_rosbag2(path, config)
    assert aligned.metadata["extrinsic_x_y_yaw"] is None
    np.testing.assert_array_equal(aligned.observed["scan_base_pose"], aligned.observed["scan_pose"])
    np.testing.assert_array_equal(aligned.intervals.operator.weights_s, H_SECONDS)
    a = aligned.intervals
    reference = IntervalOperator.from_times(a.ticks.time_ns, a.ticks.yaw,
                                            a.ticks.time_ns[[20, 25, 30]], a.ticks.time_ns[[25, 30, 35]])
    np.testing.assert_array_equal(reference.displacement(a.ticks.nominal),
                                  a.operator.displacement(a.ticks.nominal))
    destination = directory / "odom-1"
    write_odom1(bag, destination)
    archive = destination / "observed.npz"
    manifest = json.loads((destination / "metadata.json").read_bytes())
    assert manifest["artifact_sha256"]["observed.npz"] == sha256(archive.read_bytes()).hexdigest()
    with np.load(archive, allow_pickle=False) as stored:
        assert set(stored.files) == out.keys()
        for key in stored.files:
            np.testing.assert_array_equal(stored[key], out[key])
    return displacement_error, design_error


def test_synthetic_round_trip_and_asynchronous_operator(tmp_path):
    verify_bag_fixtures(tmp_path)


@pytest.mark.parametrize("imu,lia,passed", [((910,), (), True), ((910,), (910,), True), ((910,), (920,), False)])
def test_imu_2_strict_packet_loss(tmp_path, imu, lia, passed):
    path = tmp_path / "loss"
    config = _bag(path, missing_imu=imu, missing_lia=lia)
    if passed:
        bag = ingest_rosbag2(path, config)
        assert bag.metadata["imu_2"]["pair_loss_fraction"] == 0.005
        assert bag.metadata["imu_2"]["imu_sequence_gaps"] == [91]
        assert not bag.intervals.ticks.window_valid[46:56].any()
        assert bag.intervals.ticks.window_valid[56]
    else:
        with pytest.raises(BagGateError, match="strictly less") as failure:
            ingest_rosbag2(path, config)
        assert failure.value.diagnostics["pair_loss_fraction"] == 0.01


def test_missing_scan_sequence_and_timestamp_gap(tmp_path):
    path = tmp_path / "source-sequence"
    bag = ingest_rosbag2(path, _bag(path, absent=(2,)))
    assert np.flatnonzero(bag.observed["scan_gap_after"]).tolist() == [1]
    assert bag.intervals.reasons[1] & Rejection.MISSING_SCAN
    assert bag.metadata["scan_sequence_gaps"] == [{"after": 1, "before": 3, "unobserved": 1}]

    path = tmp_path / "schedule"
    config = _bag(path, scans=(402, 510, 718), sequence=False, schedule=True)
    bag = ingest_rosbag2(path, config)
    assert bag.observed["scan_gap_after"].tolist() == [False, True, False]
    assert bag.intervals.reasons[1] & Rejection.MISSING_SCAN
    with pytest.raises(ValueError, match="ambiguous scan identity"):
        ingest_rosbag2(path, replace(config, scan_schedule_ns=()))


def test_short_gap_is_rejected_when_source_sequence_detects_loss(tmp_path):
    path = tmp_path / "sequence"
    config = _bag(path, scans=(410, 450, 490, 530), absent=(1,))
    bag = ingest_rosbag2(path, config)
    assert bag.observed["scan_gap_after"].tolist() == [True, False, False]


def test_sensor_origin_yaw_pi_and_static_chain(tmp_path):
    path = tmp_path / "chain"
    offset = (0.120, 0.0, np.pi)
    transforms = [("base_link", "mast", (0.10, 0, 0)), ("mast", "laser", (0.02, 0, np.pi))]
    bag = ingest_rosbag2(path, _bag(path, transforms=transforms, extrinsic=offset))
    np.testing.assert_allclose(bag.observed["scan_base_pose"], [_body(ms) for ms in IRREGULAR], atol=3e-16)


def test_rejects_dependent_and_ambiguous_frames_and_clock_reset(tmp_path):
    path = tmp_path / "reset"
    with pytest.raises(BagGateError, match="Clock discontinuity") as failure:
        ingest_rosbag2(path, _bag(path, reset=True))
    assert failure.value.diagnostics["/imu/data"]
    path = tmp_path / "frames"
    config = _bag(path, frame="unexpected_pose_origin")
    with pytest.raises(ValueError, match="odometry frames"):
        ingest_rosbag2(path, config)
    with pytest.raises(ValueError, match="independent"):
        replace(config, reference_topic="/talos/odom_est")
    path = tmp_path / "dependent"
    config = _bag(path, transforms=[("lidar_odom", "laser", EXTRINSIC)])
    with pytest.raises(ValueError, match="Dependent reference frame"):
        ingest_rosbag2(path, config)
    path = tmp_path / "ambiguous"
    config = _bag(path, transforms=[("base_link", "laser", EXTRINSIC), ("mast", "laser", EXTRINSIC)])
    with pytest.raises(ValueError, match="Ambiguous"):
        ingest_rosbag2(path, config)


def test_cdr_rejects_truncation_and_unsupported_encodings():
    data = _message(cdr.LIA, ORIGIN, "base_link", None)
    with pytest.raises(ValueError, match="Truncated"):
        cdr.decode(cdr.LIA, data[:-1])
    with pytest.raises(ValueError, match="plain"):
        cdr.decode(cdr.LIA, b"\0\x07" + data[2:])


def test_publication_links_require_each_format_and_reject_escape(tmp_path):
    from experiments.e4_odom_sim.publication import FIGURE_FILES, check_report_links

    repo = tmp_path / "workspace"
    root = repo / "results"
    root.mkdir(parents=True)
    links = []
    for name in sorted(FIGURE_FILES):
        (root / name).write_bytes(b"fixture")
        links.append(f"[Figure]({name})")
    report = "\n".join(links)
    assert check_report_links(report, root, repo) == 12
    with pytest.raises(ValueError, match="lacks a relative link"):
        check_report_links("\n".join(links[:-1]), root, repo)
    (tmp_path / "outside.md").write_text("Fixture")
    with pytest.raises(ValueError, match="invalid relative"):
        check_report_links(report + "\n[Outside](../../outside.md)", root, repo)


def test_verbatim_disclosures_include_the_last_paragraph():
    from tools.dod import CCR09_DISCLOSURES, _ccr09_report_text

    report = "\n\n".join(CCR09_DISCLOSURES) + "\n"
    _ccr09_report_text(report, report)
    changed = report.replace("hardware evidence.", "deployment evidence.")
    assert changed != report
    with pytest.raises(ValueError, match="required disclosures"):
        _ccr09_report_text(changed, changed)
