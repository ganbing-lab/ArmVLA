"""串口联动仿真测试：不用真实串口、Arm-Sim 或图形桌面。"""

import json
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch

from collect.config import load_config
from collect.core.servo import FeetechBus, INST_SYNC_READ, REG_PRESENT_POSITION, load_from_config
from collect.core.simulation import FeedbackViewer, simulation_directory
from collect.tests.test_servo import FakeSerial, response


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.serial = FakeSerial()
        self.open = self.enterContext(patch('collect.core.servo.serial.Serial', return_value=self.serial))
        self.cfg = load_config()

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

    def test_reuses_only_whole_executor_reads_and_skips_busy_bus(self):
        self.cfg.pop('simulation', None)  # 旧配置默认开启
        self.enterContext(patch.object(FeedbackViewer, 'start'))
        self.enterContext(patch.object(FeedbackViewer, 'stop'))
        bus, executor, *_ = load_from_config(config=self.cfg)
        self.addCleanup(bus.close)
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

    def test_idle_poll_sends_calibrated_feedback_then_stops_on_close(self):
        self.cfg['executor_servos']['ids'] = [3, 2, 1, 4, 5, 6, 7]
        self.serial._responses.append(b''.join(response(i, 2100+i) for i in range(1, 8)))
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
                    self.assertEqual(list(packet[4:-1]), [INST_SYNC_READ, REG_PRESENT_POSITION, 2, *executor.ids])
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
