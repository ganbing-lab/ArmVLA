"""In-memory STS transport. This module has no real port or camera fallback."""
import math
import struct
import threading

from collect.core.servo import ArmServos, FeetechBus, ServoCalibration
from collect.core.mirror import MirrorController
from collect.services.arm_config import validate_arms


class VirtualSerial:
    """Consume the wire format, not the controller's Python target dictionaries."""

    def __init__(self, *, fault=False):
        self.pending = bytearray()
        self.actual = {i: 2047 for i in range(1, 8)}
        self.actual[7] = 2300
        self.target = self.actual.copy()
        self.torque = {i: False for i in (*range(1, 8), *range(11, 18))}
        self.closed = False
        self.steps = 0
        self.now = 0.
        self.fault = fault
        self.writes = 0

    @property
    def in_waiting(self):
        # Fragment the replies so the real parser has to reassemble packets.
        return min(13, len(self.pending))

    def read(self, n):
        data = bytes(self.pending[:n])
        del self.pending[:n]
        return data

    def reset_input_buffer(self):
        self.pending.clear()

    def close(self):
        self.closed = True

    def _reply(self, sid, payload, status=0):
        body = bytes([sid, 2 + len(payload), status]) + payload
        self.pending.extend(b"\xff\xff" + body + bytes([255 - sum(body) % 256]))

    def _feedback(self, sid):
        # Bounded lag, signed velocity, load and current. No physical force model.
        gap = self.target[sid] - self.actual[sid]
        delta = max(-16, min(16, round(gap / 2)))
        self.actual[sid] += delta
        velocity = abs(delta) * 50 | (0x8000 if delta < 0 else 0)
        load = min(1000, abs(gap) * 2) | (0x400 if gap < 0 else 0)
        current = (4 + abs(delta)) | (0x8000 if delta < 0 else 0)
        return struct.pack("<HHH7xH", self.actual[sid], velocity, load, current)

    def _read_group(self, ids, size):
        t = self.steps / 50
        if size == 2 and list(ids) == list(range(11, 18)):
            if self.fault and self.steps >= 4:
                raise RuntimeError("virtual fault did not latch")
            self.now = t + .0005
            for sid in ids:
                if sid == 17:
                    value = (4000 + round(900 * math.sin(t * 3))) % 4096
                else:
                    value = 2047 + round(160 * math.sin(t * (sid - 9) * .55))
                self._reply(sid, struct.pack("<H", value))
        elif size == 2 and ids == bytes([7]):
            self._reply(7, struct.pack("<H", self.actual[7]))
        elif size == 15 and list(ids) == list(self.actual):
            self.now = t + .002
            for sid in reversed(ids):
                self._reply(sid, self._feedback(sid), 0x20 if self.fault and sid == 7 else 0)
            self.steps += 1
        else:
            raise ValueError("unexpected virtual read")

    def write(self, data):
        if (self.closed or len(data) < 6 or data[:2] != b"\xff\xff" or data[3] + 4 != len(data)
                or sum(data[2:]) % 256 != 255):
            raise ValueError("invalid STS request")
        sid, op, params = data[2], data[4], data[5:-1]
        if op == 3 and sid in self.torque and params in (b"\x28\x00", b"\x28\x01"):
            self.torque[sid] = bool(params[1])
        elif sid == 254 and op == 0x82 and params[0] == 56:
            self._read_group(params[2:], params[1])
        elif sid == 254 and op == 0x83 and params[:2] == bytes([42, 6]):
            targets = {}
            for joint, goal, _, _ in struct.iter_unpack("<BHHH", params[2:]):
                if joint in targets or not self.torque[joint] or goal > 4095:
                    raise ValueError("invalid virtual target")
                targets[joint] = goal
            if targets.keys() != self.actual.keys():
                raise ValueError("incomplete virtual command")
            self.target = targets
            self.now = self.steps / 50 + .001
            self.writes += 1
        else:
            raise ValueError("unexpected STS command")
        return len(data)


class VirtualBus(FeetechBus):
    def __init__(self, fault=False):
        # Deliberately don't call FeetechBus.__init__: no serial port, no Arm-Sim.
        self.ser = VirtualSerial(fault=fault)
        self._lock = threading.RLock()
        self._simulation = None


def build_rig(config, *, fault=False):
    cal = ServoCalibration(config["servo_calibration"])
    ctrl = config["controller_servos"]
    if (ctrl["ids"] != list(range(11, 18)) or config["executor_servos"]["ids"] != list(range(1, 8))):
        raise ValueError("virtual rig requires the standard SymArm servo IDs")
    mapping, clamp = validate_arms(config, cal)
    bus = VirtualBus(fault)
    executor = ArmServos(bus, config["executor_servos"]["ids"], cal)
    controller = ArmServos(bus, ctrl["ids"], cal)
    mirror = MirrorController(executor, controller, mapping, clamp=clamp,
                              gripper_control=config.get("gripper_control"), clock=lambda: bus.ser.now)
    controller.disable_torque()
    executor.enable_torque()
    return bus, mirror
