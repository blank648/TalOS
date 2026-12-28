"""Decode the plain CDR1 messages used by the Humble SQLite3 adapter."""

import struct

from .plant import NS_PER_SECOND


COMMAND = "ackermann_msgs/msg/AckermannDriveStamped"
IMU = "sensor_msgs/msg/Imu"
LIA = "geometry_msgs/msg/Vector3Stamped"
SCAN = "sensor_msgs/msg/LaserScan"
TF = "tf2_msgs/msg/TFMessage"
ODOM = "nav_msgs/msg/Odometry"
QUALITY = "diagnostic_msgs/msg/DiagnosticArray"


class CDR:
    def __init__(self, data):
        if data[:2] not in (b"\x00\x00", b"\x00\x01") or len(data) < 4:
            raise ValueError("Expected plain big-endian or little-endian ROS 2 CDR1")
        self.order = "<" if data[1] else ">"
        self.data = memoryview(data)[4:]
        self.offset = 0

    def take(self, size, alignment=1):
        start = (self.offset + alignment - 1) // alignment * alignment
        self.offset = start + size
        if self.offset > len(self.data):
            raise ValueError("Truncated CDR message")
        return self.data[start:self.offset]

    def numbers(self, code, count=1):
        size = struct.calcsize(code)
        return struct.unpack(f"{self.order}{count}{code}", self.take(size * count, size))

    def length(self):
        return self.numbers("I")[0]

    def sequence(self, read):
        count = self.length()
        if count > len(self.data) - self.offset:
            raise ValueError("Invalid CDR sequence length")
        return [read() for _ in range(count)]

    def string(self):
        value = bytes(self.take(self.length()))
        if not value or value[-1] != 0 or b"\0" in value[:-1]:
            raise ValueError("Invalid CDR string")
        return value[:-1].decode("utf-8")

    def header(self):
        sec = self.numbers("i")[0]
        nsec = self.length()
        if sec < 0 or nsec >= NS_PER_SECOND:
            raise ValueError("Invalid ROS acquisition timestamp")
        return sec * NS_PER_SECOND + nsec, self.string()

    def transform(self):
        stamp, parent = self.header()
        child = self.string()
        xyz = self.numbers("d", 3)
        xyzw = self.numbers("d", 4)
        return stamp, parent, child, xyz, xyzw

    def status(self):
        level = self.numbers("B")[0]
        name = self.string()
        self.string()  # message
        self.string()  # hardware ID
        return level, name, self.sequence(lambda: (self.string(), self.string()))


def decode(message_type, data):
    reader = CDR(data)
    if message_type == TF:
        value = reader.sequence(reader.transform)
        stamp, frame = None, None
    else:
        stamp, frame = reader.header()
        if message_type == IMU:
            x, y, z, w = reader.numbers("d", 4)
            reader.take(9 * 8, 8)
            gyro = reader.numbers("d", 3)[2]
            reader.take((9 + 3 + 9) * 8, 8)
            value = (gyro, w, x, y, z)
        elif message_type == LIA:
            value = reader.numbers("d", 3)[:2]
        elif message_type == COMMAND:
            steer, _, speed, _, _ = reader.numbers("f", 5)
            value = (speed, steer)
        elif message_type == SCAN:
            reader.take(7 * 4, 4)
            for _ in range(2):
                count = reader.length()
                reader.take(count * 4, 4)
            value = None  # The adapter needs the scan identity, not the range payload.
        elif message_type == ODOM:
            child = reader.string()
            xyz = reader.numbers("d", 3)
            xyzw = reader.numbers("d", 4)
            reader.take((36 + 6 + 36) * 8, 8)
            value = (child, xyz, xyzw)
        elif message_type == QUALITY:
            value = reader.sequence(reader.status)
        else:
            raise ValueError(f"Unsupported ROS message type {message_type}")
    if len(reader.data) - reader.offset > 3:
        raise ValueError("Unexpected trailing CDR data")
    return stamp, frame, value
