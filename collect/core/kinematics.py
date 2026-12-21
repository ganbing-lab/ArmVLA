"""Local six-axis pose steps using the Arm-Sim left arm (mm and radians)."""

from math import radians
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np


STEPS_MM = (2, 5, 10, 30)
STEPS_DEG = (1, 2, 5)
TRANSLATIONS = ('x', 'y', 'z')
ROTATIONS = ('roll', 'pitch', 'yaw')
# Convert rotation error to an equivalent displacement for the damped solve.
ROTATION_WEIGHT_MM = 120.0
MAX_JOINT_DELTA = radians(12)


class Unreachable(ValueError):
    """The requested local step cannot be executed within the configured limits."""


class ArmKinematics:
    def __init__(self, calibration, ids, tcp_mm):
        self.cal = calibration
        self.ids = tuple(ids)
        self.limits = np.array([self.cal.angle_limits_rad(sid) for sid in self.ids])
        self.tcp = np.asarray(tcp_mm, dtype=float)
        if self.tcp.shape != (3,) or not np.isfinite(self.tcp).all():
            raise ValueError('skydive_ik.tcp_mm 需要三个有限数值。')

        # The bundled URDF has translation-only joint origins. Its axes already
        # include the Arm-Sim sign corrections and the J6 zero adjustment.
        model = ET.parse(Path(__file__).with_name('arm_kinematics.urdf'))
        joints = model.findall('joint')
        if [j.get('name') for j in joints] != ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'grip']:
            raise ValueError('Arm-Sim 关节顺序错误。')
        if any(j.find('origin').get('rpy') for j in joints):
            raise ValueError('此模型需要无初始旋转的关节坐标系。')
        self.offsets = np.array([np.fromstring(j.find('origin').get('xyz'), sep=' ')
                                 for j in joints[:6]]) * 1000
        axes = np.array([np.fromstring(j.find('axis').get('xyz'), sep=' ') for j in joints])
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        self.axes = axes[:6]
        # Tool X points down the fingers, Y along the jaw hinge, Z toward the moving jaw.
        forward, left = -axes[5], -axes[6]
        self.tool = np.column_stack((forward, left, np.cross(forward, left)))

    def angles(self, positions):
        return np.array([self.cal.enc_to_rad(sid, positions[sid]) for sid in self.ids])

    def forward(self, angles):
        """Return the TCP, tool rotation and spatial geometric Jacobian in Link0."""
        position = np.zeros(3)
        rotation = np.eye(3)
        origins = np.empty((6, 3))
        axes = np.empty((6, 3))
        for index, angle in enumerate(angles):
            position += rotation @ self.offsets[index]
            origins[index] = position
            axis = self.axes[index]
            axes[index] = rotation @ axis
            rotation = rotation @ cv2.Rodrigues(axis * angle)[0]
        rotation = rotation @ self.tool
        position += rotation @ self.tcp
        jacobian = np.vstack((np.cross(axes, position - origins).T, axes.T))
        return position, rotation, jacobian

    def _solve(self, start, goal, orientation):
        lower = np.maximum(self.limits[:, 0], start - MAX_JOINT_DELTA)
        upper = np.minimum(self.limits[:, 1], start + MAX_JOINT_DELTA)
        angles = start.copy()
        for _ in range(32):
            position, rotation, jacobian = self.forward(angles)
            error = np.concatenate((goal - position, cv2.Rodrigues(orientation @ rotation.T)[0].ravel()))
            if np.linalg.norm(error[:3]) < 0.05 and np.linalg.norm(error[3:]) < radians(0.03):
                return angles
            jacobian[3:] *= ROTATION_WEIGHT_MM
            error[3:] *= ROTATION_WEIGHT_MM
            # Damped least squares limits amplification near singularities.
            normal = jacobian.T @ jacobian + 4.0 ** 2 * np.eye(6)
            update = np.linalg.solve(normal, jacobian.T @ error)
            angles = np.clip(angles + update, lower, upper)
        raise Unreachable('当前姿态下无法完成这一步，请缩小步长或在关节页调整姿态。')

    def step(self, positions, axis, amount):
        """Solve a base-frame translation or a tool-frame rotation around the TCP."""
        start = self.angles(positions)
        goal, orientation, _ = self.forward(start)
        if axis in TRANSLATIONS and abs(amount) in STEPS_MM:
            goal[TRANSLATIONS.index(axis)] += amount
        elif axis in ROTATIONS and abs(amount) in STEPS_DEG:
            vector = np.zeros(3)
            vector[ROTATIONS.index(axis)] = radians(amount)
            orientation = orientation @ cv2.Rodrigues(vector)[0]
        else:
            raise ValueError('无效的末端点动方向或步长。')
        angles = self._solve(start, goal, orientation)
        targets = {}
        for sid, angle in zip(self.ids, angles):
            # rad_to_enc truncates. Choose the closer adjacent encoder value to
            # avoid accumulating a one-count bias on repeated small steps.
            count = self.cal.rad_to_enc(sid, angle)
            high = self.cal.encoder_limits(sid)[1]
            choices = (count, min(count + 1, high))
            targets[sid] = min(choices, key=lambda enc: abs(self.cal.enc_to_rad(sid, enc) - angle))
        actual, rotation, _ = self.forward(self.angles(targets))
        rotation_error = np.linalg.norm(cv2.Rodrigues(orientation @ rotation.T)[0])
        if np.linalg.norm(goal - actual) > 0.8 or rotation_error > radians(0.25):
            raise Unreachable('编码器精度不足以完成该动作，请调整步长。')
        return targets
