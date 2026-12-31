"""镜像控制逻辑测试（不需要硬件）"""

import time
import unittest
from unittest.mock import patch

from collect.core.mirror import MirrorController
from collect.services.session import JointTelemetry


class FakeArm:
    def __init__(self, ids, rad=None):
        self.ids = list(ids)
        self.rad = dict(rad or {i: 0.0 for i in self.ids})
        self.written = []
        self.read_count = 0
        self.feedback_timeouts = []
        self.fail = False
        self.last_read_issue = ''
        self.last_positions_enc = {}
        self.enc = {servo_id: 2047 for servo_id in self.ids}
        self.cal = FakeCalibration(self)

    def read_positions_enc(self, servo_ids=None, *, timeout=0.05):
        self.read_count += 1
        ids = self.ids if servo_ids is None else servo_ids
        if self.fail:
            return {servo_id: None for servo_id in ids}
        return {servo_id: self.enc.get(servo_id, 2047) for servo_id in ids}

    def read_positions_rad(self):
        self.read_count += 1
        if self.fail:
            return {i: None for i in self.ids}
        return dict(self.rad)

    def read_feedback(self, *, timeout):
        self.read_count += 1
        self.feedback_timeouts.append(timeout)
        self.last_positions_enc = self.enc.copy()
        if self.fail:
            return None
        return [self.rad[i] for i in self.ids], tuple(JointTelemetry(i, 6.5, -5) for i in self.ids)

    def write_positions_rad(self, rad_dict, speed=500):
        self.written.append(dict(rad_dict))


class FakeCalibration:
    def __init__(self, arm):
        self.arm = arm

    def enc_dict_to_rad(self, enc):
        return {
            servo_id: None if value is None else self.arm.rad.get(servo_id, 0.0)
            for servo_id, value in enc.items()
        }

    def encoder_limits(self, servo_id):
        return (2047, 2683) if servo_id == 7 else (1023, 3071)

    def angle_limits_rad(self, servo_id):
        return (0.0, 1.0) if servo_id == 7 else (-1.0, 1.0)

    def enc_to_rad(self, servo_id, enc):
        if servo_id == 7:
            return (enc - 2047) / 636
        return self.arm.rad.get(servo_id, 0.0)


def make_mirror(read_feedback=True, paused=False):
    controller = FakeArm([11, 12], {11: 0.0, 12: 0.0})
    executor = FakeArm([1, 2], {1: 0.1, 2: 0.2})
    mirror = MirrorController(
        executor_arm=executor,
        controller_arm=controller,
        mirror_map={11: 1, 12: 2},
        clamp={11: (-0.7854, 0.7854)},
        read_feedback=read_feedback,
    )
    if paused:
        mirror.pause()
    return mirror, controller, executor


class TestMapping(unittest.TestCase):
    def test_clamp_and_write(self):
        mirror, controller, executor = make_mirror()
        controller.rad = {11: 1.0, 12: -0.2}
        mirror._tick()

        self.assertEqual(executor.written[-1], {1: 0.7854, 2: -0.2})
        self.assertEqual(mirror.last_command_rad, [0.7854, -0.2])

    def test_actual_is_readback_not_command(self):
        mirror, controller, executor = make_mirror()
        controller.rad = {11: 0.5, 12: 0.0}
        executor.rad = {1: 0.123, 2: 0.456}
        mirror._tick()

        # 指令值来自操控臂，实际值来自执行臂回读，两者必须能区分
        self.assertEqual(mirror.last_command_rad, [0.5, 0.0])
        self.assertEqual(mirror.last_actual_rad, [0.123, 0.456])
        ts, values = mirror.last_sample
        self.assertEqual(values, [0.123, 0.456])
        self.assertGreater(ts, 0.0)

    def test_zero_offset_gripper_maps_through(self):
        mirror, controller, executor = make_mirror()
        controller.rad = {11: 0.0, 12: 1.0}   # 12 无钳位
        mirror._tick()
        self.assertEqual(executor.written[-1][2], 1.0)


class TestIncrementalGripper(unittest.TestCase):
    def make_gripper_mirror(self, initial_knob=4095, initial_gripper=2300, feedback=False):
        controller = FakeArm(list(range(11, 18)))
        executor = FakeArm(list(range(1, 8)))
        controller.enc[17] = initial_knob
        executor.enc[7] = initial_gripper
        mirror = MirrorController(
            executor, controller, {sid: sid - 10 for sid in range(11, 17)},
            read_feedback=feedback,
            gripper_control={
                'max_close_lead_enc': 16,
                'controller_servo_id': 17,
                'executor_servo_id': 7,
                'increasing_opens': True,
                'controller_counts_per_turn': 4096,
            },
        )
        return mirror, controller, executor

    def test_blocked_closing_discards_excess_and_reverses_immediately(self):
        mirror, controller, executor = self.make_gripper_mirror(feedback=True)
        mirror._tick()
        for knob in (3500, 3000, 2500):
            controller.enc[17] = knob
            self.assertTrue(mirror._tick())
            self.assertAlmostEqual(executor.written[-1][7], (2284 - 2047) / 636)
        executor.enc[7] = 2290
        mirror._tick()
        controller.enc[17] = 2000
        executor.fail = True
        self.assertFalse(mirror._tick())
        self.assertEqual(mirror._gripper_target_enc, 2274)
        controller.enc[17] = 1500
        mirror._tick()
        self.assertEqual(mirror._gripper_target_enc, 2274)
        controller.enc[17] = 1600
        mirror._tick()
        self.assertGreater(mirror._gripper_target_enc, 2274)

    def test_encoder_wrap_4095_to_zero_is_one_positive_step(self):
        mirror, controller, _ = self.make_gripper_mirror()
        mirror._tick()
        controller.enc[17] = 0
        mirror._tick()
        self.assertAlmostEqual(mirror._gripper_target_enc, 2300 + 636 / 4096)

    def test_encoder_wrap_zero_to_4095_is_one_negative_step(self):
        mirror, controller, _ = self.make_gripper_mirror(initial_knob=0)
        mirror._tick()
        controller.enc[17] = 4095
        mirror._tick()
        self.assertAlmostEqual(mirror._gripper_target_enc, 2300 - 636 / 4096)

    def test_full_turn_opens_once_then_saturates_until_reversed(self):
        mirror, controller, _ = self.make_gripper_mirror(initial_knob=0)
        mirror.pause()
        mirror._tick()
        for encoder in range(1, 4096):
            controller.enc[17] = encoder
            mirror._tick()
        controller.enc[17] = 0
        mirror._tick()
        self.assertEqual(mirror._gripper_target_enc, 2683)

        for encoder in range(1, 4096):
            controller.enc[17] = encoder
            mirror._tick()
        controller.enc[17] = 0
        mirror._tick()
        self.assertEqual(mirror._gripper_target_enc, 2683)
        controller.enc[17] = 4095
        mirror._tick()
        self.assertAlmostEqual(mirror._gripper_target_enc, 2683 - 636 / 4096)


class TestFeedback(unittest.TestCase):
    def test_paused_does_not_write_but_keeps_reading(self):
        mirror, controller, executor = make_mirror(paused=True)
        controller.rad = {11: 0.2, 12: 0.2}
        executor.rad = {1: 0.3, 2: 0.4}
        mirror._tick()

        self.assertEqual(executor.written, [])
        self.assertEqual(mirror.last_actual_rad, [0.3, 0.4])

    def test_controller_read_failure_still_updates_actual(self):
        mirror, controller, executor = make_mirror()
        controller.fail = True
        executor.rad = {1: 0.3, 2: 0.4}
        mirror._tick()

        self.assertEqual(executor.written, [])
        self.assertIsNone(mirror.last_command_rad)
        self.assertEqual(mirror.last_actual_rad, [0.3, 0.4])

    def test_feedback_disabled(self):
        mirror, controller, executor = make_mirror(read_feedback=False)
        controller.rad = {11: 0.1, 12: 0.1}
        mirror._tick()

        self.assertEqual(len(executor.written), 1)
        self.assertIsNone(mirror.last_actual_rad)
        self.assertEqual(mirror.last_sample, (mirror.last_command_timestamp, [0.1, 0.1]))
        self.assertEqual(mirror.joint_sample_source, 'command')
        self.assertEqual(executor.read_count, 0)

    def test_feedback_failure_does_not_record_command(self):
        mirror, _, executor = make_mirror()
        executor.fail = True
        mirror._tick()
        self.assertEqual(len(executor.written), 1)
        self.assertIsNone(mirror.last_sample)
        self.assertEqual(mirror.joint_sample_source, 'encoder')

    def test_feedback_uses_only_remaining_cycle_budget(self):
        mirror, _, executor = make_mirror()
        with patch('collect.core.mirror.time.perf_counter', return_value=10.0):
            mirror._tick(deadline=10.020)
            mirror._tick(deadline=10.002)
            mirror._tick(deadline=9.999)
        self.assertEqual(len(executor.written), 3)
        self.assertEqual(len(executor.feedback_timeouts), 2)
        self.assertAlmostEqual(executor.feedback_timeouts[0], 0.020)
        self.assertAlmostEqual(executor.feedback_timeouts[1], 0.002)

    def test_feedback_after_eight_ms_is_accepted_if_it_fits_the_cycle(self):
        mirror, _, executor = make_mirror()
        with patch('collect.core.mirror.time.perf_counter', return_value=10.002):
            with patch.object(executor, 'read_feedback', side_effect=lambda *, timeout: (
                ([0.3, 0.4], (JointTelemetry(0, 0, 0),) * 2) if timeout >= 0.012 else None
            )):
                mirror._tick(deadline=10.020)
        self.assertEqual(mirror.last_actual_rad, [0.3, 0.4])

    def test_sample_timestamp_is_monotonic(self):
        mirror, controller, executor = make_mirror()
        mirror._tick()
        first = mirror.last_actual_timestamp
        time.sleep(0.05)  # Windows 上 monotonic 分辨率约 15.6ms
        mirror._tick()
        self.assertGreater(mirror.last_actual_timestamp, first)


class TestLifecycle(unittest.TestCase):
    def test_three_failed_reads_latch_servo_diagnostic(self):
        mirror, _, executor = make_mirror()
        executor.fail = True
        executor.last_read_issue = 'ID 7 状态 0x20'
        mirror._running = True
        mirror.started_at = time.perf_counter()
        mirror.on_error = lambda error: None
        mirror._loop()
        self.assertEqual(len(executor.written), 3)
        self.assertIn('ID 7 状态 0x20', str(mirror.fault))

    def test_start_stop(self):
        mirror, controller, executor = make_mirror()
        mirror.start()
        time.sleep(0.05)
        self.assertGreater(controller.read_count, 0)
        mirror.stop()
        self.assertFalse(mirror._running)


if __name__ == '__main__':
    unittest.main()
