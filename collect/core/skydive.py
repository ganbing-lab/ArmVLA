"""Discrete joint control for the Skydive workbench."""

from dataclasses import dataclass
import logging
from math import radians
from time import monotonic

from .kinematics import ArmKinematics, STEPS_DEG, Unreachable
from .servo import ArmServos, ServoCalibration, load_from_config
from .simulation import FeedbackViewer

MOVE_SPEED = 120
MOVE_TIMEOUT = 2.0
POSITION_TOLERANCE = 3


@dataclass
class Move:
    target: int
    deadline: float
    closing: bool


@dataclass
class PoseMove:
    targets: dict[int, int]
    deadline: float


class PreviewBus:
    """In-memory encoder feedback for trying the controls without hardware."""

    def __init__(self, positions, calibration, options, config_path):
        self.positions = positions.copy()
        self._simulation = None
        if options.get('enabled', True):
            try:
                viewer = FeedbackViewer(None, tuple(positions), calibration, options.get('directory'), config_path)
                viewer.start()
                self._simulation = viewer
            except Exception:
                logging.exception('无法启动演练仿真窗口')

    def sync_read_positions(self, ids, *, timeout, errors):
        if self._simulation is not None:
            self._simulation.observe(self.positions)
        return {sid: self.positions[sid] for sid in ids}

    def sync_write_positions(self, positions, *, speed):
        self.positions.update(positions)
        if self._simulation is not None:
            self._simulation.observe(self.positions)

    def set_torque(self, servo_id, enable):
        pass

    def close(self):
        if self._simulation is not None:
            self._simulation.stop()
            self._simulation = None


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
        self.moves: dict[int, Move] = {}
        self.pose_move = None
        self.joint_ids = self.ids[:6]
        tcp = config.get('skydive_ik', {}).get('tcp_mm', [105.0, -0.46, -7.69])
        self.model = ArmKinematics(self.cal, self.joint_ids, tcp)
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
            bus = PreviewBus(positions, self.cal, self.config.get('simulation', {}), self.config_path)
            arm = ArmServos(bus, list(self.ids), self.cal)
        else:
            config = {
                **self.config,
                'serial': {**self.config['serial'], 'timeout': 0.05},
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
        self.moves.clear()
        self.pose_move = None

    def _hold(self, ids, positions):
        targets = {sid: positions[sid] for sid in ids}
        self.arm.bus.sync_write_positions(targets, speed=MOVE_SPEED)

    def pause(self, positions=None):
        active = self.active_ids
        self.lock()
        if active:
            try:
                self._hold(active, self._read() if positions is None else positions)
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

    @property
    def active_ids(self):
        active = set(self.moves)
        if self.pose_move is not None:
            active.update(self.joint_ids)
        return active

    @property
    def pose_busy(self):
        return self.pose_move is not None or any(sid in self.moves for sid in self.joint_ids)

    def jog_pose(self, axis, amount):
        if not self.enabled:
            return '请先启用移动。'
        if self.pose_busy:
            return '等待当前关节动作完成。'
        try:
            positions = self._read()
            targets = self.model.step(positions, axis, amount)
            distances = {sid: abs(target - positions[sid]) for sid, target in targets.items()}
            longest = max(distances.values())
            if longest == 0:
                return '本步小于编码器分辨率。'
            # One SYNC WRITE starts all six axes. Zero denotes unlimited servo speed.
            speeds = {sid: max(1, round(MOVE_SPEED * distance / longest))
                      for sid, distance in distances.items()}
            self.arm.bus.sync_write_positions(targets, speed=speeds)
            self.pose_move = PoseMove(targets, monotonic() + longest / MOVE_SPEED + MOVE_TIMEOUT)
        except Unreachable as error:
            return str(error)
        except Exception:
            self.lock(fault=True)
            raise
        return '末端移动中。'

    def jog(self, servo_id, direction, step_deg):
        if not self.enabled:
            return '请先启用移动。'
        if servo_id in self.active_ids:
            return f'等待 ID {servo_id} 的动作反馈。'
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
            self.moves[servo_id] = Move(target, monotonic() + MOVE_TIMEOUT, closing)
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
        if not self.moves and self.pose_move is None:
            return None

        now = monotonic()
        expired = []
        pose_timed_out = False
        # Keep the arm reserved until the entire pose settles. The gripper is independent.
        if self.pose_move is not None:
            reached = all(abs(positions[sid] - target) <= POSITION_TOLERANCE
                          for sid, target in self.pose_move.targets.items())
            if reached:
                self.pose_move = None
            elif now >= self.pose_move.deadline:
                pose_timed_out = True
                expired.extend(self.joint_ids)

        for sid, move in list(self.moves.items()):
            if abs(positions[sid] - move.target) <= POSITION_TOLERANCE:
                del self.moves[sid]
            elif now >= move.deadline:
                if move.closing:
                    self.pause(positions)
                    return '夹爪可能已接触物体，移动已暂停。查看画面后再启用。'
                expired.append(sid)

        if expired:
            try:
                self._hold(expired, positions)
            except Exception:
                self.lock(fault=True)
                raise
            if pose_timed_out:
                self.pose_move = None
            for sid in expired:
                self.moves.pop(sid, None)
            ids = '、'.join(map(str, expired))
            return f'ID {ids} 到位超时，已按实测位置结束本步，可继续点动。'
        if not self.moves and self.pose_move is None:
            return '单步完成。'
        return None
