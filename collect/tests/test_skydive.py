"""Hardware-free checks for the Skydive command path."""

import unittest
from unittest.mock import patch

from collect.config import CONFIG_PATH, load_config
from collect.core.skydive import SkydiveArm


class TestSkydiveArm(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config['simulation'] = {'enabled': False}
        self.control = SkydiveArm(self.config, CONFIG_PATH)
        self.control.connect()
        self.addCleanup(self.control.disconnect)
        self.bus = self.control.arm.bus

    def test_pose_uses_fresh_feedback_and_one_synchronized_write(self):
        self.control.enable()
        self.bus.positions[2] += 100
        before = self.bus.positions.copy()
        with patch.object(self.bus, 'sync_write_positions', wraps=self.bus.sync_write_positions) as send:
            self.control.jog_pose('z', 30)
            send.assert_called_once()
            targets = send.call_args.args[0]
            self.assertEqual(set(targets), set(range(1, 7)))
            self.assertEqual(targets, self.control.model.step(before, 'z', 30))
            speeds = send.call_args.kwargs['speed']
            self.assertTrue(all(1 <= speed <= 120 for speed in speeds.values()))
            self.assertGreater(speeds[2], speeds[6])
            self.control.jog_pose('x', 2)
            self.control.jog(1, 1, 1)
            self.assertEqual(send.call_count, 1)
            self.control.jog(7, 1, 2)
            self.assertEqual(send.call_count, 2)
        self.assertEqual(self.control.poll(), '单步完成。')
        self.assertFalse(self.control.active_ids)

    def test_pose_waits_for_manual_joints_and_pauses_with_gripper(self):
        self.control.enable()
        self.control.jog(3, 1, 1)
        self.control.jog_pose('roll', 2)
        self.assertIsNone(self.control.pose_move)
        self.control.poll()
        self.control.jog(7, 1, 2)
        self.control.jog_pose('yaw', 2)
        self.assertEqual(self.control.active_ids, set(range(1, 8)))
        self.bus.positions[5] -= 10
        with patch.object(self.bus, 'sync_write_positions') as send:
            self.control.pause()
            send.assert_called_once_with(self.bus.positions, speed=120)
        self.assertFalse(self.control.active_ids)
        self.assertFalse(self.control.enabled)

    def test_pose_timeout_holds_group_without_interrupting_gripper(self):
        self.control.enable()
        self.control.jog_pose('x', 10)
        self.control.jog(7, 1, 2)
        self.bus.positions[1] -= 10
        self.bus.positions[7] -= 10
        self.assertIsNone(self.control.poll())
        self.assertTrue(self.control.pose_busy)
        self.control.pose_move.deadline = 0
        with patch.object(self.bus, 'sync_write_positions') as send:
            self.assertIn('超时', self.control.poll())
            expected = {sid: self.bus.positions[sid] for sid in range(1, 7)}
            send.assert_called_once_with(expected, speed=120)
        self.assertEqual(self.control.active_ids, {7})
        self.assertTrue(self.control.enabled)
        self.assertFalse(self.control.fault)

    def test_unreachable_pose_has_no_write_or_fault(self):
        self.control.enable()
        self.bus.positions[1] = self.control.cal.encoder_limits(1)[1]
        with patch.object(self.bus, 'sync_write_positions') as send:
            self.assertIn('无法完成', self.control.jog_pose('x', 30))
            send.assert_not_called()
        self.assertFalse(self.control.pose_busy)
        self.assertTrue(self.control.enabled)
        self.assertFalse(self.control.fault)

    def test_pose_write_failure_latches_fault(self):
        self.control.enable()
        with patch.object(self.bus, 'sync_write_positions', side_effect=OSError('write failed')):
            with self.assertRaises(OSError):
                self.control.jog_pose('x', 2)
        self.assertTrue(self.control.fault)
        self.assertFalse(self.control.active_ids)

    def test_one_step_from_feedback_and_no_queue(self):
        self.control.enable()
        self.bus.positions[2] = 2150
        self.control.jog(2, 1, 2)
        self.assertLess(self.bus.positions[2], 2150)  # J2 has reverse calibration.
        target = self.bus.positions[2]
        self.control.jog(2, -1, 5)
        self.assertEqual(self.bus.positions[2], target)
        j3 = self.bus.positions[3]
        self.control.jog(3, 1, 2)
        self.assertGreater(self.bus.positions[3], j3)
        self.assertEqual(set(self.control.moves), {2, 3})
        self.bus.positions[2] = 2150
        self.assertIsNone(self.control.poll())
        self.assertEqual(set(self.control.moves), {2})
        self.bus.positions[2] = target
        self.assertEqual(self.control.poll(), '单步完成。')

    def test_pause_holds_all_active_joints_in_one_write(self):
        self.control.enable()
        for sid in (1, 3, 7):
            self.control.jog(sid, 1, 2)
            self.bus.positions[sid] -= 8
        measured = {sid: self.bus.positions[sid] for sid in (1, 3, 7)}
        with patch.object(self.bus, 'sync_write_positions') as send:
            self.control.pause()
            send.assert_called_once_with(measured, speed=120)
        self.assertFalse(self.control.moves)
        self.assertFalse(self.control.enabled)

    def test_overlapping_jogs_have_independent_deadlines(self):
        self.control.enable()
        initial = self.bus.positions.copy()
        with patch('collect.core.skydive.monotonic', return_value=1):
            self.control.jog(1, 1, 2)
            self.control.jog(3, 1, 2)
        with patch('collect.core.skydive.monotonic', return_value=2):
            self.control.jog(2, 1, 2)
        j2_target = self.bus.positions[2]
        self.bus.positions.update(initial)
        with patch('collect.core.skydive.monotonic', return_value=self.control.moves[1].deadline):
            with patch.object(self.bus, 'sync_write_positions') as send:
                self.assertIn('到位超时', self.control.poll())
                send.assert_called_once_with({1: initial[1], 3: initial[3]}, speed=120)
        self.assertEqual(set(self.control.moves), {2})
        self.assertEqual(self.control.moves[2].target, j2_target)
        self.control.jog(1, -1, 2)
        self.assertEqual(set(self.control.moves), {1, 2})

    def test_jog_clamps_at_encoder_limit(self):
        self.control.enable()
        hi = self.control.cal.encoder_limits(1)[1]
        self.bus.positions[1] = hi - 1
        self.control.jog(1, 1, 5)
        self.assertEqual(self.bus.positions[1], hi)
        self.control.poll()
        self.assertEqual(self.control.jog(1, 1, 5), '已到该方向的配置限位。')
        self.assertFalse(self.control.moves)

    def test_gripper_respects_close_lead_and_encoder_direction(self):
        self.config['servo_calibration'][7]['reverse'] = True
        self.config['gripper_control']['increasing_opens'] = False
        control = SkydiveArm(self.config, CONFIG_PATH)
        control.connect()
        self.addCleanup(control.disconnect)
        control.enable()
        bus = control.arm.bus
        current = bus.positions[7]
        control.jog(7, 1, 5)
        self.assertEqual(bus.positions[7], current + 16)
        control.poll()
        control.jog(7, -1, 5)
        self.assertLess(bus.positions[7], current)

    def test_pause_replaces_only_active_target_with_feedback(self):
        self.control.enable()
        self.control.jog(4, 1, 5)
        self.bus.positions[4] -= 10
        with patch.object(self.bus, 'sync_write_positions', wraps=self.bus.sync_write_positions) as send:
            self.control.pause()
            send.assert_called_once_with({4: self.bus.positions[4]}, speed=120)
            self.control.jog(3, 1, 2)
            self.assertEqual(send.call_count, 1)
        self.assertTrue(self.control.torque_requested)
        self.assertFalse(self.control.enabled)

    def test_feedback_failure_latches_fault(self):
        self.control.enable()
        self.bus.positions[1] = None
        with self.assertRaisesRegex(RuntimeError, 'ID 1'):
            self.control.poll()
        self.assertTrue(self.control.fault)
        self.assertFalse(self.control.enabled)
        self.assertEqual(self.control.positions, {})
        with self.assertRaises(RuntimeError):
            self.control.enable()

    def test_resume_read_failure_preserves_existing_torque(self):
        self.control.enable()
        self.control.pause()
        self.bus.positions[1] = None
        with patch.object(self.bus, 'set_torque') as set_torque:
            with self.assertRaisesRegex(RuntimeError, 'ID 1'):
                self.control.enable()
            set_torque.assert_not_called()
        self.assertTrue(self.control.torque_requested)
        self.assertTrue(self.control.fault)

    def test_joint_timeout_holds_feedback_and_allows_next_jog(self):
        self.control.enable()
        before = self.bus.positions[1]
        self.control.jog(1, 1, 5)
        self.bus.positions[1] = before + 10
        with patch('collect.core.skydive.monotonic', return_value=self.control.moves[1].deadline):
            with patch.object(self.bus, 'sync_write_positions', wraps=self.bus.sync_write_positions) as send:
                self.assertIn('可继续点动', self.control.poll())
                send.assert_called_once_with({1: before + 10}, speed=120)
        self.assertFalse(self.control.moves)
        self.assertFalse(self.control.fault)
        self.assertTrue(self.control.enabled)
        self.assertTrue(self.control.torque_requested)
        self.control.jog(1, -1, 1)
        self.assertLess(self.bus.positions[1], before + 10)
        self.assertEqual(self.control.poll(), '单步完成。')

    def test_timeout_hold_write_failure_locks(self):
        self.control.enable()
        before = self.bus.positions[1]
        self.control.jog(1, 1, 5)
        self.bus.positions[1] = before
        with patch('collect.core.skydive.monotonic', return_value=self.control.moves[1].deadline):
            with patch.object(self.bus, 'sync_write_positions', side_effect=OSError('write failed')):
                with self.assertRaisesRegex(OSError, 'write failed'):
                    self.control.poll()
        self.assertTrue(self.control.fault)
        self.assertFalse(self.control.enabled)

    def test_gripper_contact_replaces_target_and_pauses(self):
        self.control.enable()
        self.control.jog(1, 1, 2)
        self.bus.positions[1] -= 8
        before = self.bus.positions[7]
        self.control.jog(7, -1, 5)
        self.bus.positions[7] = before
        with patch('collect.core.skydive.monotonic', return_value=self.control.moves[7].deadline + 1):
            with patch.object(self.bus, 'sync_write_positions', wraps=self.bus.sync_write_positions) as send:
                self.assertIn('已暂停', self.control.poll())
                send.assert_called_once_with({1: self.bus.positions[1], 7: before}, speed=120)
        self.assertFalse(self.control.moves)
        self.assertFalse(self.control.enabled)
        self.assertFalse(self.control.fault)


if __name__ == '__main__':
    unittest.main()
