"""Arm-Sim geometry and quantized local pose control, without a servo bus."""

from math import radians
import unittest

import cv2
import numpy as np

from collect.config import load_config
from collect.core.kinematics import ArmKinematics, ROTATIONS, STEPS_DEG, STEPS_MM, TRANSLATIONS
from collect.core.servo import ServoCalibration


class TestKinematics(unittest.TestCase):
    def setUp(self):
        config = load_config()
        self.cal = ServoCalibration(config['servo_calibration'])
        self.model = ArmKinematics(self.cal, range(1, 7), config['skydive_ik']['tcp_mm'])
        self.zero = {sid: 2047 for sid in self.model.ids}

    def test_arm_sim_zero_and_jacobian(self):
        position, rotation, _ = self.model.forward(np.zeros(6))
        np.testing.assert_allclose(position, [556.545812, 362.899237, -23.157974], atol=1e-5)
        np.testing.assert_allclose(rotation[:, 0], [0.99764388, -0.06860525, 0.0], atol=1e-7)
        angles = np.radians([15, -20, 18, 23, -27, 12])
        position, rotation, jacobian = self.model.forward(angles)
        epsilon = 1e-6
        for i, axis in enumerate(np.eye(6)):
            moved, turned, _ = self.model.forward(angles + axis * epsilon)
            np.testing.assert_allclose((moved - position) / epsilon, jacobian[:3, i], atol=0.001)
            delta = (turned @ rotation.T - np.eye(3)) / epsilon
            np.testing.assert_allclose([delta[2, 1], delta[0, 2], delta[1, 0]], jacobian[3:, i], atol=1e-6)

    def test_all_directions_and_steps_from_home(self):
        position, rotation, _ = self.model.forward(self.model.angles(self.zero))
        for axis in TRANSLATIONS + ROTATIONS:
            for step in STEPS_MM if axis in TRANSLATIONS else STEPS_DEG:
                for amount in (step, -step):
                    with self.subTest(axis=axis, amount=amount):
                        targets = self.model.step(self.zero, axis, amount)
                        actual, turned, _ = self.model.forward(self.model.angles(targets))
                        goal = position.copy()
                        expected = rotation.copy()
                        if axis in TRANSLATIONS:
                            goal[TRANSLATIONS.index(axis)] += amount
                        else:
                            vector = np.eye(3)[ROTATIONS.index(axis)] * radians(amount)
                            expected = rotation @ cv2.Rodrigues(vector)[0]
                        self.assertLess(np.linalg.norm(actual - goal), 0.8)
                        error = cv2.Rodrigues(turned @ expected.T)[0]
                        self.assertLess(np.linalg.norm(error), radians(0.25))

    def test_tcp_offset_and_invalid_step(self):
        wrist = ArmKinematics(self.cal, self.model.ids, [0, 0, 0])
        position, _, _ = wrist.forward(np.zeros(6))
        np.testing.assert_allclose(position, [451.855376, 371.006878, -15.507715], atol=1e-5)
        with self.assertRaises(ValueError):
            self.model.step(self.zero, 'z', 200)
        with self.assertRaises(ValueError):
            ArmKinematics(self.cal, self.model.ids, [0, 1, float('nan')])
