"""串口联动仿真测试：不用真实串口、Arm-Sim 或图形桌面。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock, patch

from serial import SerialTimeoutException

from collect.config import CONFIG_PATH, load_config
from collect.core.servo import FeetechBus, INST_SYNC_READ, REG_PRESENT_POSITION, load_from_config
from collect.core.simulation import FeedbackViewer, simulation_directory
from collect.core.skydive import SkydiveArm
from collect.tests.test_servo import FakeSerial, response


def linked_checkout(base):
    root = base / '任意目录' / 'nested tasks' / 'checkout'
    admin = base / 'main checkout' / '.git' / 'worktrees' / 'task'
    root.mkdir(parents=True)
    admin.mkdir(parents=True)
    (root / '.git').write_text('gitdir: ../../../main checkout/.git/worktrees/task\n', encoding='utf-8')
    (admin / 'commondir').write_text('../..\n', encoding='utf-8')
    return root


class TestSimulationPaths(unittest.TestCase):
    def test_renamed_worktree_and_local_override(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = linked_checkout(base)
            (base / 'Arm-Sim').mkdir()
            with patch('collect.core.simulation.__file__', str(root / 'collect/core/simulation.py')):
                self.assertEqual(simulation_directory(None, None), base / 'Arm-Sim')
                sibling = root.parent / 'Arm-Sim'
                sibling.mkdir()
                self.assertEqual(simulation_directory(None, None), sibling)
                cfg = root / 'collect/config.yaml'
                self.assertEqual(simulation_directory('../custom', cfg), root / 'custom')

    def test_missing_worktree_metadata_falls_back_to_sibling(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / 'checkout'
            root.mkdir()
            (root / '.git').write_text('gitdir: missing')
            with patch('collect.core.simulation.__file__', str(root / 'collect/core/simulation.py')):
                self.assertEqual(simulation_directory(None, None), root.parent / 'Arm-Sim')


def poll_response(sid, position):
    frame = bytearray(response(sid, position)[:-1])
    frame[3] = 6
    frame.extend([0x12, 0x34])  # 速度不是位置
    frame.append(FeetechBus._checksum(frame))
    return bytes(frame)


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.serial = FakeSerial()
        self.serial.write_timeout = 0.5
        self.open = self.enterContext(patch('collect.core.servo.serial.Serial', return_value=self.serial))
        self.cfg = load_config()

    def test_skydive_serial_uses_config_and_measured_positions(self):
        self.cfg['simulation'] = {'enabled': True, 'directory': '../custom-sim'}
        control = SkydiveArm(self.cfg, CONFIG_PATH)
        measured = {sid: 2047 + sid for sid in control.ids}
        self.serial._responses.append(b''.join(response(sid, value) for sid, value in measured.items()))
        with patch('collect.core.servo.FeedbackViewer') as viewer:
            control.connect('COM42')
            try:
                viewer.assert_called_once()
                self.assertEqual(viewer.call_args.args[-2:], ('../custom-sim', CONFIG_PATH))
                viewer.return_value.start.assert_called_once_with()
                viewer.return_value.observe.assert_called_once_with(measured)
            finally:
                control.disconnect()
            viewer.return_value.stop.assert_called_once_with()

    def test_skydive_preview_sends_whole_frames_without_serial(self):
        self.cfg.pop('simulation', None)
        control = SkydiveArm(self.cfg, CONFIG_PATH)
        child = Mock()
        child.poll.return_value = None
        written = threading.Event()
        child.stdin.write.side_effect = lambda line: written.set()
        with patch.object(Path, 'is_file', return_value=True), \
                patch('collect.core.simulation.subprocess.Popen', return_value=child) as launch:
            control.connect()
            try:
                self.assertTrue(written.wait(2))
                launch.assert_called_once()
                self.assertIn('--preview', launch.call_args.args[0])
                self.assertEqual(json.loads(child.stdin.write.call_args.args[0])[1][:6], [0.0] * 6)
                control.enable()
                control.jog_pose('z', 5)
                control.jog(7, 1, 2)
                control.poll()
                written.clear()
                control.poll()
                self.assertTrue(written.wait(2))
                expected = [control.cal.enc_to_rad(sid, control.positions[sid]) for sid in control.ids]
                self.assertEqual(json.loads(child.stdin.write.call_args.args[0])[1], expected)
                self.assertGreater(expected[1], 0)
                self.open.assert_not_called()
            finally:
                control.disconnect()
            child.stdin.close.assert_called_once()
            child.wait.assert_called_once()

    def test_skydive_respects_disabled_simulation_in_both_modes(self):
        self.cfg['simulation'] = {'enabled': False}
        control = SkydiveArm(self.cfg, CONFIG_PATH)
        self.serial._responses.append(b''.join(response(sid, 2047) for sid in control.ids))
        with patch.object(FeedbackViewer, 'start') as start:
            for port in (None, 'COM42'):
                control.connect(port)
                control.disconnect()
            start.assert_not_called()

    def test_only_successful_connection_starts_one_viewer(self):
        with patch('collect.core.servo.FeedbackViewer') as viewer:
            self.open.side_effect = OSError('busy')
            with self.assertRaises(OSError):
                FeetechBus('test')
            viewer.assert_not_called()
            self.open.side_effect = None
            bus = FeetechBus('test')
            bus.set_position(1, 2000)
            bus.sync_write_positions({1: 2500})
            viewer.return_value.start.assert_called_once_with()
            viewer.return_value.observe.assert_not_called()
            bus.close()
            bus.close()
            viewer.return_value.stop.assert_called_once_with()

    def test_disabled_no_process_or_poll(self):
        self.cfg['simulation'] = {'enabled': False}
        with patch('collect.core.servo.FeedbackViewer') as viewer:
            bus, *_ = load_from_config(config=self.cfg)
            bus._poll_simulation()
            bus.close()
            viewer.assert_not_called()
            self.assertFalse(self.serial.written)

    def test_relative_path_is_resolved_from_config(self):
        cfg = Path.cwd() / 'custom' / 'settings.yaml'
        self.assertEqual(simulation_directory('../external', cfg), Path.cwd() / 'external')

    def manual_poll_bus(self):
        self.cfg.pop('simulation', None)  # 旧配置默认开启
        self.enterContext(patch.object(FeedbackViewer, 'start'))
        self.enterContext(patch.object(FeedbackViewer, 'stop'))
        bus, executor, *_ = load_from_config(config=self.cfg)
        self.addCleanup(bus.close)
        return bus, executor

    def test_reuses_only_whole_executor_reads_and_skips_busy_bus(self):
        bus, executor = self.manual_poll_bus()
        viewer = bus._simulation
        self.serial._responses.append(b''.join(response(i, 2047+i) for i in reversed(executor.ids)))
        executor.read_positions_enc()
        sample = viewer.latest
        self.assertEqual(sample[1], tuple(2047+i for i in executor.ids))
        bus._poll_simulation()
        self.assertEqual(len(self.serial.written), 1)
        self.serial._responses.append(response(11, 1000))
        bus.sync_read_positions([11])
        self.serial._responses.append(response(7, 2100))
        bus.sync_read_positions([7])
        self.serial._responses.append(response(1, 2100))
        executor.read_positions_enc(timeout=0.005)
        viewer.observe({i: 65535 for i in executor.ids})
        self.assertIs(viewer.latest, sample)
        viewer.last_read -= 1
        with bus._lock:
            poller = threading.Thread(target=bus._poll_simulation)
            poller.start()
            poller.join(timeout=1)
            self.assertFalse(poller.is_alive())
        self.assertEqual(len(self.serial.written), 4)

    def test_late_poll_cannot_supply_foreground_feedback_or_reverse(self):
        bus, executor = self.manual_poll_bus()
        viewer = bus._simulation
        viewer.last_read -= 1
        bus._poll_simulation()  # 全部超时，补读回复在前台开始读夹爪后到达
        late = poll_response(7, 2100)
        self.serial._responses.extend([late[:8], late[8:] + response(7, 2400)])
        self.assertEqual(executor.read_positions_enc([7]), {7: 2400})
        self.assertIsNone(viewer.latest)
        viewer.last_read -= 1
        self.serial._responses.append(response(7, 2300) + b''.join(
            poll_response(i, 2200+i) for i in executor.ids))
        bus._poll_simulation()
        self.assertEqual(viewer.latest[1][-1], 2207)
        self.assertEqual(executor.last_positions_enc, {7: 2400})
        self.assertEqual(self.serial.write_timeout, 0.5)

    def test_stalled_poll_write_is_bounded_and_restores_foreground_timeout(self):
        bus, _ = self.manual_poll_bus()
        bus._simulation.last_read -= 1
        started = threading.Event()
        timeouts = []

        def write(data):
            timeouts.append(self.serial.write_timeout)
            if data[4] == INST_SYNC_READ:
                started.set()
                time.sleep(self.serial.write_timeout)
                raise TimeoutError('poll write')
            return len(data)

        self.serial.write = write
        errors = []

        def poll():
            try:
                bus._poll_simulation()
            except TimeoutError as exc:
                errors.append(str(exc))

        worker = threading.Thread(target=poll)
        worker.start()
        self.assertTrue(started.wait(1))
        before = time.perf_counter()
        bus.set_torque(1, False)
        self.assertLess(time.perf_counter() - before, 0.25)
        worker.join(1)
        self.assertFalse(errors)
        self.assertEqual(timeouts, [0.004, 0.5])

    def test_transient_poll_timeout_keeps_window_and_recovers_with_feedback(self):
        child = Mock()
        child.poll.return_value = None
        received = threading.Event()
        child.stdin.write.side_effect = lambda line: received.set()
        original_write = self.serial.write
        attempts = []

        def write(data):
            attempts.append(data)
            if len(attempts) == 1:
                raise SerialTimeoutException('poll timed out')
            self.serial._responses.append(b''.join(poll_response(i, 2100+i) for i in data[7:-1]))
            return original_write(data)

        self.serial.write = write
        with patch.object(Path, 'is_file', return_value=True), \
                patch('collect.core.simulation.subprocess.Popen', return_value=child) as launch:
            bus = FeetechBus('test', config=self.cfg)
            try:
                self.assertTrue(received.wait(2))
                self.assertGreaterEqual(len(attempts), 2)
                launch.assert_called_once()
                child.stdin.close.assert_not_called()
                self.assertEqual(bus._simulation.latest[1][-1], 2107)
            finally:
                bus.close()
            child.stdin.close.assert_called_once()

    def test_idle_poll_sends_calibrated_feedback_then_stops_on_close(self):
        self.cfg['executor_servos']['ids'] = [3, 2, 1, 4, 5, 6, 7]
        self.serial._responses.append(b''.join(poll_response(i, 2100+i) for i in range(1, 8)))
        child = Mock()
        child.poll.return_value = None
        written = threading.Event()
        child.stdin.write.side_effect = lambda line: written.set()
        with patch.object(Path, 'is_file', return_value=True), \
                patch('collect.core.simulation.subprocess.Popen', return_value=child) as launch:
            bus, executor, *_ = load_from_config(config=self.cfg)
            try:
                self.assertTrue(written.wait(2))
                launch.assert_called_once()
                self.open.assert_called_once()
                for packet in self.serial.written:
                    self.assertEqual(list(packet[4:-1]), [INST_SYNC_READ, REG_PRESENT_POSITION, 4, *executor.ids])
                _, angles = json.loads(child.stdin.write.call_args.args[0])
                self.assertEqual(angles, [executor.cal.enc_to_rad(i, 2100+i) for i in executor.ids])
                self.assertLess(angles[1], 0)  # J2 只反向一次
                self.assertGreater(angles[6], 0)
                self.assertEqual(executor.last_positions_enc, {})
            finally:
                bus.close()
            child.stdin.close.assert_called_once()
            child.wait.assert_called_once()

    def test_missing_simulator_does_not_break_bus(self):
        with patch.object(Path, 'is_file', return_value=False), self.assertLogs(level='ERROR'):
            bus = FeetechBus('test')
            bus.close()
        self.assertEqual(self.serial.written, [])


if __name__ == '__main__':
    unittest.main()
