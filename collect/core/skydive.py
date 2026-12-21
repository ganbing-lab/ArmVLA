"""Discrete joint control for the Skydive workbench."""

from dataclasses import dataclass
from math import radians
from time import monotonic

from .servo import ArmServos, ServoCalibration, load_from_config

STEPS_DEG = (1, 2, 5)
MOVE_SPEED = 120
MOVE_TIMEOUT = 2.0
POSITION_TOLERANCE = 3


@dataclass
class Move:
    servo_id: int
    target: int
    deadline: float
    closing: bool


class PreviewBus:
    """In-memory encoder feedback for trying the controls without hardware."""

    def __init__(self, positions):
        self.positions = positions.copy()

    def sync_read_positions(self, ids, *, timeout, errors):
        return {sid: self.positions[sid] for sid in ids}

    def sync_write_positions(self, positions, *, speed):
        self.positions.update(positions)

    def set_torque(self, servo_id, enable):
        pass

    def close(self):
        pass


class SkydiveArm:
    def __init__(self, config, config_path):
        self.config = config
        self.config_path = config_path
        self.ids = tuple(config['executor_servos']['ids'])
        self.cal = ServoCalibration(config['servo_calibration'])
        gripper = config['gripper_control']
        self.gripper_id = gripper['executor_servo_id']
        self.open_direction = 1 if gripper.get('increasing_opens', True) else -1
        close_lead = gripper.get('max_close_lead_enc')
        if close_lead is not None and (type(close_lead) is not int or close_lead < 1):
            raise ValueError('夹爪闭合上限必须是正整数编码器计数。')
        self.close_lead = min(16, close_lead if close_lead is not None else 16)
        if len(set(self.ids)) != 7 or len(self.ids) != 7 or self.gripper_id != self.ids[-1]:
            raise ValueError('需要依次配置六个执行关节和夹爪。')
        self.arm = None
        self.positions = {}
        self.move = None
        self.enabled = False
        self.torque_requested = False
        self.fault = False

    def connect(self, port=None):
        if self.arm is not None:
            raise RuntimeError('请先断开当前连接。')
        if port is None:
            positions = {sid: self.cal.rad_to_enc(sid, 0.0) for sid in self.ids}
            lo, hi = self.cal.encoder_limits(self.gripper_id)
            positions[self.gripper_id] = (lo + hi) // 2
            bus = PreviewBus(positions)
            arm = ArmServos(bus, list(self.ids), self.cal)
        else:
            config = {
                **self.config,
                'serial': {**self.config['serial'], 'timeout': 0.05},
                'simulation': {'enabled': False},
            }
            bus, arm, *_ = load_from_config(self.config_path, config=config, port=port)
        self.arm = arm
        try:
            self._read()
        except Exception:
            try:
                bus.close()
            finally:
                self.arm = None
            raise
        self.fault = False

    def _read(self):
        self.positions = {}
        values = self.arm.read_positions_enc()
        if any(values.get(sid) is None for sid in self.ids):
            raise RuntimeError(self.arm.last_read_issue or '执行臂反馈不完整。')
        for sid, value in values.items():
            low, high = self.cal.encoder_limits(sid)
            if not low <= value <= high:
                raise RuntimeError(f'ID {sid} 实测位置 {value} 超出配置限位 {low}–{high}。')
        self.positions = values
        return values

    def enable(self):
        if self.arm is None or self.fault or self.enabled:
            raise RuntimeError('当前无法启用移动。')
        enabling_torque = False
        try:
            positions = self._read()
            self.arm.bus.sync_write_positions(positions, speed=MOVE_SPEED)
            if not self.torque_requested:
                enabling_torque = True
                self.torque_requested = True
                self.arm.enable_torque()
        except Exception as error:
            self.lock(fault=True)
            if enabling_torque:
                try:
                    self.release()
                except Exception as release_error:
                    raise RuntimeError(f'{error}；{release_error}') from error
            raise
        self.enabled = True

    def lock(self, *, fault=False):
        self.enabled = False
        self.fault |= fault
        self.move = None

    def pause(self, positions=None):
        move = self.move
        self.lock()
        if move is not None:
            try:
                sid = move.servo_id
                if positions is None:
                    positions = self._read()
                self.arm.bus.sync_write_positions({sid: positions[sid]}, speed=MOVE_SPEED)
            except Exception:
                self.lock(fault=True)
                raise

    def release(self):
        self.lock()
        if self.torque_requested:
            try:
                self.arm.disable_torque()
            except Exception:
                self.lock(fault=True)
                raise
            self.torque_requested = False

    def disconnect(self):
        self.release()
        if self.arm is not None:
            self.arm.bus.close()
            self.arm = None
        self.positions = {}
        self.fault = False

    def jog(self, servo_id, direction, step_deg):
        if not self.enabled or self.move is not None:
            return '等待当前动作反馈，或先启用移动。'
        if servo_id not in self.ids or direction not in (-1, 1) or step_deg not in STEPS_DEG:
            raise ValueError('无效的单步动作。')
        try:
            current = self._read()[servo_id]
            angle = self.cal.enc_to_rad(servo_id, current)
            delta = direction * radians(step_deg)
            closing = False
            if servo_id == self.gripper_id:
                # Gripper buttons use encoder direction, which is independent of reverse calibration.
                rad_per_count = self.cal.enc_to_rad(servo_id, 1) - self.cal.enc_to_rad(servo_id, 0)
                counts = max(1, round(abs(delta / rad_per_count)))
                closing = direction != self.open_direction
                if closing:
                    counts = min(counts, self.close_lead)
                low, high = self.cal.encoder_limits(servo_id)
                target = max(low, min(high, current + direction * counts))
            else:
                target = self.cal.rad_to_enc(servo_id, angle + delta)
            if current == target:
                return '已到该方向的配置限位。'
            self.arm.bus.sync_write_positions({servo_id: target}, speed=MOVE_SPEED)
            self.move = Move(servo_id, target, monotonic() + MOVE_TIMEOUT, closing)
        except Exception:
            self.lock(fault=True)
            raise
        return '动作已发送，等待位置反馈。'

    def poll(self):
        try:
            positions = self._read()
        except Exception:
            self.lock(fault=True)
            raise
        move = self.move
        if move is None:
            return None
        if abs(positions[move.servo_id] - move.target) <= POSITION_TOLERANCE:
            self.move = None
            return '单步完成。'
        if monotonic() < move.deadline:
            return None
        if move.closing:
            self.pause(positions)
            return '夹爪可能已接触物体，移动已暂停。查看画面后再启用。'
        try:
            sid = move.servo_id
            self.arm.bus.sync_write_positions({sid: positions[sid]}, speed=MOVE_SPEED)
        except Exception:
            self.lock(fault=True)
            raise
        self.move = None
        return f'ID {sid} 到位超时，已按实测位置结束本步，可继续点动。'
