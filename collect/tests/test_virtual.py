"""The offline rig must never need the user's cameras, serial port or dataset."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from collect.telemetry import load_telemetry
from collect.timestamps import DEFAULT_NAMES, load_joint_table
from collect.virtual.__main__ import run
from collect.virtual.capture import capture
from collect.virtual.rig import VirtualSerial


class VirtualTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "rig"
        self.enterContext(patch("collect.core.servo.serial.Serial", side_effect=AssertionError("real serial")))
        self.enterContext(patch("collect.core.camera_modes.capture", side_effect=AssertionError("real camera")))
        self.enterContext(patch("collect.core.simulation.FeedbackViewer.start", side_effect=AssertionError("sim")))

    def test_capture_and_failure_reports(self):
        result = run(self.root, 2, None)
        self.assertIsNone(result["conversion"])
        normal, servo, camera = result["capture"]
        self.assertEqual(normal["commands"], 100)
        self.assertEqual(servo["commands"], 3)
        self.assertIn("ID 7 状态 0x20", servo["reason"])
        self.assertIn("wrist", camera["reason"])
        self.assertFalse(list((self.root / "faults").rglob("meta.json")))
        self.assertEqual(len(list((self.root / "faults").rglob("quality.json"))), 2)
        ep = self.root / "raw" / normal["episode"]
        meta = json.loads((ep / "meta.json").read_text(encoding="utf8"))
        self.assertIs(meta["test_only"], True)
        self.assertEqual(meta["telemetry_source"], "simulated")
        self.assertEqual(meta["frame_counts"], {"chest": 60, "wrist": 60})
        stamps, joints = load_joint_table(ep)
        self.assertEqual(stamps, [i / 50 + .002 for i in range(100)])
        signals = load_telemetry(ep, meta, DEFAULT_NAMES, stamps)
        self.assertEqual(signals["current"][0], [26.] * 7)
        self.assertTrue(any(current < 0 for row in signals["current"] for current in row))
        with self.assertRaises(ValueError):
            load_telemetry(ep, dict(meta, test_only=False), DEFAULT_NAMES, stamps)
        with (ep / "motion.csv").open(encoding="utf8", newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 100)
        self.assertEqual(float(rows[10]["command_timestamp"]), .2 + .001)
        self.assertEqual(float(rows[10]["controller_timestamp"]), .2 + .0005)
        # The knob crosses 4095 early in this recording. No full-stroke jump is allowed.
        self.assertLess(float(rows[2]["controller_17"]), 0)
        self.assertGreater(joints[2][-1], joints[0][-1])
        self.assertLess(max(abs(a[-1] - b[-1]) for a, b in zip(joints, joints[1:])), .04)
        with self.assertRaises(FileExistsError):
            run(self.root, 2, None)

    def test_invalid_runs_never_create_an_episode(self):
        with self.assertRaises(ValueError):
            run(self.root, 31, None)
        with self.assertRaises(FileNotFoundError):
            run(self.root, 3, self.root / "missing")
        self.assertFalse(self.root.exists())

    def test_transport_checks_packet_boundaries_and_checksum(self):
        port = VirtualSerial()
        for packet in (b"", bytes([255, 255, 1, 4, 3, 40, 1, 205])):
            with self.assertRaises(ValueError):
                port.write(packet)
        self.assertFalse(any(port.torque.values()))

    def test_same_virtual_clock_gives_repeatable_motion(self):
        files = []
        for n in (1, 2):
            out = self.root / str(n)
            result = capture(out, 2)
            ep = out / result["episode"]
            files.append([(ep / name).read_bytes() for name in
                          ("joints.csv", "motion.csv", "telemetry.csv", "wrist_frames.csv")])
        self.assertEqual(*files)
