"""Exercise physical input and control boundaries without hardware or a Tk window."""
import unittest
from unittest.mock import Mock, patch

from collect.config import load_config
from collect.core.mirror import MirrorController
from collect.core.servo import ArmServos, ServoCalibration, load_from_config, INST_SYNC_WRITE
from collect.tests.test_servo import make_bus, response, feedback_response
from collect.ui.servo_slider_test import ServoSliderTest


class ControlBounds(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cal = ServoCalibration(self.cfg['servo_calibration'])

    def test_validate_before_open(self):
        serial = self.enterContext(patch('collect.core.servo.serial.Serial'))
        for path, bad in [
            (('executor_servos', 'ids'), [1, 2, 3, 4, 5, 6, 17]),
            (('executor_servos', 'ids'), [1, 2, 3, 4, 5, 6, 254]),
            (('controller_servos', 'ids'), [11, 12, 13, 14, 15, 16, 16]),
            (('controller_servos', 'mirror_map', 13), 4),
            (('servo_calibration', 2, 'range_rad'), float('nan')),
            (('mirror_clamp', 11, 'min'), 1),
            (('mirror_clamp', 11), {'min': True, 'max': True}),
            (('gripper_control', 'controller_servo_id'), 7),
            (('gripper_control', 'max_close_lead_enc'), -1),
            (('recording', 'mirror_hz'), 0),
            (('recording', 'read_executor_feedback'), 'false'),
        ]:
            cfg = load_config()
            parent = cfg
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = bad
            with self.subTest(path=path, bad=bad), self.assertRaises(ValueError):
                load_from_config(config=cfg)
        serial.assert_not_called()

    def test_missing_frequency_and_ambiguous_calibration_keys(self):
        serial = self.enterContext(patch('collect.core.servo.serial.Serial'))
        del self.cfg['recording']['mirror_hz']
        with self.assertRaisesRegex(ValueError, 'mirror_hz'):
            load_from_config(config=self.cfg)
        for key in (1.7, True, '01'):
            cfg = load_config()
            cal = cfg['servo_calibration']
            cal[key] = cal.pop(1)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'ID'):
                load_from_config(config=cfg)
        serial.assert_not_called()

    def test_invalid_controller_does_not_send(self):
        ctrl = self.cfg['controller_servos']
        replies = [response(i, 65535 if i == 13 else 2047) for i in ctrl['ids']]
        replies.extend(feedback_response(i, 2047, 0, 0, 0) for i in range(1, 8))
        bus = make_bus(replies)
        source = ArmServos(bus, ctrl['ids'], self.cal)
        arm = ArmServos(bus, list(range(1, 8)), self.cal)
        mirror = MirrorController(arm, source, ctrl['mirror_map'], gripper_control=self.cfg['gripper_control'])
        queue = mirror.samples.attach()
        self.assertFalse(mirror._tick())
        self.assertIn('ID 13', source.last_read_issue)
        self.assertTrue(queue.empty())
        self.assertFalse(any(b[4] == INST_SYNC_WRITE for b in bus.ser.written))

    def test_invalid_feedback_is_not_a_sample(self):
        bus = make_bus([feedback_response(3, 4096, 0, 0, 0)])
        arm = ArmServos(bus, [3], self.cal)
        self.assertIsNone(arm.read_feedback())
        self.assertIn('4096', arm.last_read_issue)
        self.assertIsNone(arm.last_positions_enc[3])
        knob = ArmServos(make_bus([response(17, 4095)]), [17], self.cal)
        self.assertEqual(knob.read_positions_enc(), {17: 4095})

    def test_round_trip_all_executor_counts(self):
        for sid in self.cfg['executor_servos']['ids']:
            lo, hi = self.cal.encoder_limits(sid)
            for count in range(lo, hi + 1):
                self.assertEqual(self.cal.rad_to_enc(sid, self.cal.enc_to_rad(sid, count)), count)

    def test_invalid_group_rejected_before_write(self):
        arm = ArmServos(make_bus(), [1, 7], self.cal)
        for targets in ({1: 0., 7: float('nan')}, {7: float('inf')}, {11: .2}, {True: 0}):
            with self.assertRaises(ValueError):
                arm.write_positions_rad(targets)
        self.assertFalse(arm.bus.ser.written)


class SliderFailure(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('collect.ui.servo_slider_test.messagebox.showerror'))
        self.ui = ui = ServoSliderTest.__new__(ServoSliderTest)
        self.arm = ui.arm = Mock(ids=[1])
        self.arm.read_positions_rad.return_value = {1: 0}
        ui._connected = ui._bounds_applied = True
        ui._torque_enabled = ui._torque_unknown = False
        ui._bounds = (-1, 1)
        ui.current_positions = {1: 0}
        ui._pending_writes = {}
        ui._scales, ui._values, ui._labels = {1: Mock()}, {1: Mock()}, {1: Mock()}
        for name in ('bus', '_connect_button', '_port_selector', '_disconnect_button',
                     '_apply_bounds_button', '_torque_button', '_status', 'destroy'):
            setattr(ui, name, Mock())

    def test_recheck_positions_before_enable(self):
        self.arm.read_positions_rad.return_value = {1: 1.1}
        self.ui._toggle_torque()
        self.arm.enable_torque.assert_not_called()

    def test_retry_failed_disable_without_enabling_motion(self):
        ui = self.ui
        ui._toggle_torque()
        self.arm.disable_torque.side_effect = [OSError('failed'), None]
        ui._toggle_torque()
        self.assertTrue(ui._torque_unknown)
        ui._scales[1].configure.assert_called_with(state='disabled')
        ui._write_position(1, .2)
        self.arm.write_positions_rad.assert_not_called()
        ui._disconnect()
        self.assertEqual(self.arm.disable_torque.call_count, 2)
        self.assertFalse(ui._connected)

    def test_rollback_failure_and_cancelled_close(self):
        self.arm.enable_torque.side_effect = OSError('failed')
        self.arm.disable_torque.side_effect = [OSError('failed'), OSError('failed'), None]
        self.ui._toggle_torque()
        with patch('collect.ui.servo_slider_test.messagebox.askyesno', return_value=False):
            self.ui._on_close()
        self.ui.destroy.assert_not_called()
        self.ui.bus.close.assert_not_called()
        self.assertTrue(self.ui._torque_unknown)
        self.ui._toggle_torque()
        self.assertFalse(self.ui._torque_unknown)
        self.arm.enable_torque.assert_called_once()
