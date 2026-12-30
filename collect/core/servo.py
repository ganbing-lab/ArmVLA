"""
Feetech舵机串口通信封装
支持：位置读写、速度/电流/负载回读、扭矩开关、编码器→弧度换算
协议：STS系列（FF FF ID LEN INST ... CHK）
"""

import logging
import math
import struct
import threading
import time
from typing import Dict, List, Optional, Tuple

import serial

from ..config import CONFIG_PATH, load_config
from ..services.session import JointTelemetry
from ..services.arm_config import servo_id as parse_servo_id, validate_arms
from .simulation import FeedbackViewer


# ---------------------------------------------------------------------------
# 寄存器地址
# ---------------------------------------------------------------------------
REG_TORQUE_ENABLE   = 0x28   # 扭矩使能，1=开，0=关
REG_GOAL_POSITION   = 0x2A   # 目标位置（2字节，小端）
REG_PRESENT_POSITION = 0x38  # 当前位置（2字节，小端）

# 飞特 ST3215 12V，地址 56..70：位置、速度、负载、跳过 62..68、电流。
FEEDBACK_BLOCK = struct.Struct('<HHH7xH')
CURRENT_MA_PER_COUNT = 6.5


def _signed_magnitude(word: int, sign_bit: int) -> int:
    sign = 1 << sign_bit
    magnitude = word & (sign - 1)
    return -magnitude if word & sign else magnitude


def _positions(blocks):
    return {sid: int.from_bytes(data[:2], 'little') if data is not None else None
            for sid, data in blocks.items()}


# INST
INST_WRITE      = 0x03
INST_SYNC_WRITE = 0x83
INST_SYNC_READ  = 0x82


# ---------------------------------------------------------------------------
# 低层通信
# ---------------------------------------------------------------------------

class FeetechBus:
    """串口总线，所有舵机共用一个实例"""

    def __init__(self, port: str, baudrate: int = 1_000_000, timeout: float = 0.5,
                 *, config=None, config_path=CONFIG_PATH):
        self.ser = serial.Serial(port, baudrate, timeout=timeout, write_timeout=timeout)
        self._lock = threading.RLock()
        self._simulation = None
        try:
            cfg = load_config(config_path) if config is None else config
            options = cfg.get('simulation', {})
            if options.get('enabled', True):
                self._simulation = FeedbackViewer(
                    self, cfg['executor_servos']['ids'], ServoCalibration(cfg['servo_calibration']),
                    options.get('directory'), config_path,
                )
                self._simulation.start()
        except Exception:
            self._simulation = None
            logging.exception('无法启动执行臂仿真，串口仍可用')

    def close(self):
        viewer = None
        try:
            with self._lock:
                viewer, self._simulation = self._simulation, None
                self.ser.close()
        finally:
            if viewer is not None:
                viewer.stop()

    def _poll_simulation(self):
        # 低优先级补读：总线忙时跳过，检查和发包在同一把锁下完成。
        if not self._lock.acquire(blocking=False):
            return
        try:
            viewer = self._simulation
            if viewer is None or time.perf_counter() - viewer.last_read < 0.06:
                return
            # 补读不能沿用前台的长写超时。持锁到恢复原配置，避免影响控制写入。
            previous = self.ser.write_timeout
            try:
                if previous is None or previous > 0.004:
                    self.ser.write_timeout = 0.004
                # STS 位置后紧邻速度。多读两字节来区分迟到的补读回复，不使用速度。
                self._sync_read(viewer.ids, timeout=0.008, errors=None, data_len=4)
            except (serial.SerialTimeoutException, TimeoutError):
                # 写超时不代表串口已断开；保留最后实测帧，等下个补读周期再试。
                viewer.last_read = time.perf_counter()
            finally:
                if self.ser.write_timeout != previous:
                    self.ser.write_timeout = previous
        finally:
            self._lock.release()

    # ------------------------------------------------------------------
    # 底层包构造
    # ------------------------------------------------------------------

    @staticmethod
    def _checksum(packet: list) -> int:
        return (~sum(packet[2:])) & 0xFF

    def _write_packet(self, packet: list):
        chk = self._checksum(packet)
        packet.append(chk)
        if self.ser.write(bytes(packet)) != len(packet):
            raise OSError('串口未完整写入指令')

    # ------------------------------------------------------------------
    # 单舵机写
    # ------------------------------------------------------------------

    def write_byte(self, servo_id: int, addr: int, value: int):
        """写单字节寄存器"""
        packet = [0xFF, 0xFF, servo_id, 0x04, INST_WRITE, addr, value & 0xFF]
        with self._lock:
            self._write_packet(packet)

    def write_word(self, servo_id: int, addr: int, value: int):
        """写双字节寄存器（小端）"""
        lo = value & 0xFF
        hi = (value >> 8) & 0xFF
        packet = [0xFF, 0xFF, servo_id, 0x05, INST_WRITE, addr, lo, hi]
        with self._lock:
            self._write_packet(packet)

    def set_torque(self, servo_id: int, enable: bool):
        self.write_byte(servo_id, REG_TORQUE_ENABLE, 1 if enable else 0)

    def set_position(self, servo_id: int, position: int, speed: int = 500):
        """发送单个舵机目标位置（编码器值）"""
        pos_l = position & 0xFF
        pos_h = (position >> 8) & 0xFF
        spd_l = speed & 0xFF
        spd_h = (speed >> 8) & 0xFF
        # WRITE to 0x2A: pos(2) + time(2) + speed(2) = 6字节
        packet = [0xFF, 0xFF, servo_id, 0x09, INST_WRITE, REG_GOAL_POSITION,
                  pos_l, pos_h, 0x00, 0x00, spd_l, spd_h]
        with self._lock:
            self._write_packet(packet)

    # ------------------------------------------------------------------
    # SYNC WRITE：一条命令批量设置多个舵机位置
    # ------------------------------------------------------------------

    def sync_write_positions(self, positions: Dict[int, int], speed: int = 500):
        """
        positions: {servo_id: encoder_value}
        一次广播发送所有目标位置，延迟最低
        """
        if not positions:
            return
        ids = list(positions.keys())
        data_per_servo = 6  # pos(2) + time(2) + speed(2)
        # LEN = 1(inst) + 1(addr) + 1(data_len) + N*(1+data_per_servo) + 1(chk)
        length = 4 + len(ids) * (1 + data_per_servo)
        packet = [0xFF, 0xFF, 0xFE, length, INST_SYNC_WRITE,
                  REG_GOAL_POSITION, data_per_servo]
        spd_l = speed & 0xFF
        spd_h = (speed >> 8) & 0xFF
        for sid in ids:
            pos = positions[sid]
            pos_l = pos & 0xFF
            pos_h = (pos >> 8) & 0xFF
            packet += [sid, pos_l, pos_h, 0x00, 0x00, spd_l, spd_h]
        with self._lock:
            self._write_packet(packet)

    # ------------------------------------------------------------------
    # SYNC READ：批量读取当前位置
    # ------------------------------------------------------------------

    def sync_read_positions(self, servo_ids: List[int],
                            timeout: float = 0.05, *,
                            errors: Optional[Dict[int, int]] = None) -> Dict[int, Optional[int]]:
        """
        返回 {servo_id: encoder_value}，读取失败的返回 None
        """
        return _positions(self._sync_read(servo_ids, timeout, errors, data_len=2))

    def sync_read_feedback(self, servo_ids, timeout=0.05, *, errors=None):
        """一次广播取每台舵机从位置到电流的完整寄存器块。"""
        return self._sync_read(servo_ids, timeout, errors, data_len=FEEDBACK_BLOCK.size)

    def _sync_read(self, servo_ids, timeout, errors, *, data_len):
        ids = [int(i) for i in servo_ids]
        results: Dict[int, Optional[bytes]] = {sid: None for sid in ids}
        if not ids:
            return results

        # 构造 SYNC READ 包
        packet = [0xFF, 0xFF, 0xFE, len(ids) + 4,
                  INST_SYNC_READ, REG_PRESENT_POSITION, data_len]
        packet.extend(ids)

        deadline = time.perf_counter() + timeout
        with self._lock:
            if time.perf_counter() >= deadline:
                return results
            self.ser.reset_input_buffer()
            self._write_packet(packet)

            # FF FF ID LEN STATUS DATA... CHK
            # 只轮询 in_waiting，不做阻塞 read——串口 timeout=0.5s 时
            # 一次没数据的 read 会把 50Hz 控制循环卡住半秒。
            got = set()
            buf = b''
            while time.perf_counter() < deadline and len(got) < len(ids):
                waiting = self.ser.in_waiting
                if waiting:
                    buf += self.ser.read(waiting)
                while len(buf) >= 8:
                    if buf[:2] != b'\xff\xff' or buf[2] >= 254 or buf[3] not in (4, 6, FEEDBACK_BLOCK.size + 2):
                        buf = buf[1:]
                        continue
                    size = buf[3] + 4
                    if len(buf) < size:
                        break
                    if buf[size - 1] != self._checksum(buf[:size - 1]):
                        # 错位或损坏的候选帧不能吞掉后面可能有效的帧头。
                        buf = buf[1:]
                        continue
                    frame, buf = buf[:size], buf[size:]
                    if size != data_len + 6:
                        continue  # 完整丢弃另一种请求的迟到帧，即使 ID 相同。
                    sid = frame[2]
                    if frame[4] and sid in results and errors is not None:
                        errors[sid] = frame[4]
                    if frame[4] == 0 and sid in results and sid not in got:
                        results[sid] = frame[5:-1]
                        got.add(sid)
                if not waiting:
                    remaining = deadline - time.perf_counter()
                    if remaining > 0:
                        time.sleep(min(0.001, remaining))
            viewer = self._simulation
            if viewer is not None:
                viewer.observe(_positions(results))
        return results


# ---------------------------------------------------------------------------
# 标定与换算
# ---------------------------------------------------------------------------

class ServoCalibration:
    """编码器值 ↔ 弧度换算；每个舵机可独立配置方向与编码器限位。"""

    def __init__(self, calibration_dict: dict):
        # 兼容 zero_pos/range_enc/range_rad，并支持 min_enc/max_enc/reverse。
        self._cal: Dict[int, dict] = {}
        for key, values in calibration_dict.items():
            servo_id = parse_servo_id(key)
            cal = dict(values)
            cal.setdefault('min_enc', 0)
            cal.setdefault('max_enc', 4095)
            cal.setdefault('reverse', False)
            if (any(type(cal[k]) is not int for k in ('min_enc', 'max_enc', 'zero_pos'))
                    or type(cal['reverse']) is not bool or servo_id in self._cal):
                raise ValueError(f'舵机 {servo_id} 的标定类型无效或 ID 重复')
            if any(type(cal[k]) not in (int, float) or not math.isfinite(cal[k]) or cal[k] <= 0
                   for k in ('range_enc', 'range_rad')):
                raise ValueError(f'舵机 {servo_id} 的标定跨度必须大于 0')
            if not (0 <= cal['min_enc'] <= cal['max_enc'] <= 4095):
                raise ValueError(f'舵机 {servo_id} 的编码器限位必须满足 0 <= min_enc <= max_enc <= 4095')
            if not (cal['min_enc'] <= cal['zero_pos'] <= cal['max_enc']):
                raise ValueError(f'舵机 {servo_id} 的 zero_pos 必须落在编码器限位内')
            self._cal[servo_id] = cal

    @staticmethod
    def _raw_enc_to_rad(cal: dict, enc: int) -> float:
        angle = (enc - cal['zero_pos']) / cal['range_enc'] * cal['range_rad']
        return -angle if cal['reverse'] else angle

    def encoder_limits(self, servo_id: int) -> Tuple[int, int]:
        """Return the configured inclusive encoder limits."""
        cal = self._cal[servo_id]
        return cal['min_enc'], cal['max_enc']

    def angle_limits_rad(self, servo_id: int) -> Tuple[float, float]:
        """返回编码器上下限对应的逻辑角度上下限（升序）。"""
        cal = self._cal[servo_id]
        endpoints = (
            self._raw_enc_to_rad(cal, cal['min_enc']),
            self._raw_enc_to_rad(cal, cal['max_enc']),
        )
        return min(endpoints), max(endpoints)

    def enc_to_rad(self, servo_id: int, enc: int) -> float:
        """编码器位置转换为逻辑角度；读回值不钳位，便于识别越界。"""
        return self._raw_enc_to_rad(self._cal[servo_id], enc)

    def velocity_rad_s(self, servo_id: int, counts_per_second: int) -> float:
        cal = self._cal[servo_id]
        velocity = counts_per_second / cal['range_enc'] * cal['range_rad']
        return -velocity if cal['reverse'] else velocity

    def rad_to_enc(self, servo_id: int, rad: float) -> int:
        """角度转换为编码器位置，并按配置方向和上下限钳位。"""
        cal = self._cal[servo_id]
        if not math.isfinite(rad):
            raise ValueError(f'舵机 {servo_id} 目标角度必须是有限数')
        min_rad = self._raw_enc_to_rad(cal, cal['min_enc'])
        max_rad = self._raw_enc_to_rad(cal, cal['max_enc'])
        lower_rad, upper_rad = sorted((min_rad, max_rad))
        rad = max(lower_rad, min(upper_rad, rad))
        signed_rad = -rad if cal['reverse'] else rad
        enc = round(signed_rad / cal['range_rad'] * cal['range_enc'] + cal['zero_pos'])
        return max(cal['min_enc'], min(cal['max_enc'], enc))

    def enc_dict_to_rad(self, enc_dict: Dict[int, Optional[int]]) -> Dict[int, Optional[float]]:
        result = {}
        for sid, enc in enc_dict.items():
            if enc is None:
                result[sid] = None
            else:
                result[sid] = self.enc_to_rad(sid, enc)
        return result

    def rad_dict_to_enc(self, rad_dict: Dict[int, float]) -> Dict[int, int]:
        return {sid: self.rad_to_enc(sid, rad) for sid, rad in rad_dict.items()}


# ---------------------------------------------------------------------------
# 高层接口
# ---------------------------------------------------------------------------

class ArmServos:
    """
    单臂舵机的高层操作接口
    ids: 该臂的舵机ID列表，顺序对应 j1..j6, gripper
    """

    def __init__(self, bus: FeetechBus, ids: List[int], calibration: ServoCalibration):
        self.bus = bus
        self.ids = ids
        self.cal = calibration
        self.last_read_issue = ''
        self.last_positions_enc = {}

    def enable_torque(self):
        for sid in self.ids:
            self.bus.set_torque(sid, True)
            time.sleep(0.005)

    def disable_torque(self):
        failures = []
        for sid in self.ids:
            try:
                self.bus.set_torque(sid, False)
            except Exception as error:
                failures.append((sid, error))
            time.sleep(0.005)
        if failures:
            failed_ids = ', '.join(str(sid) for sid, _ in failures)
            raise RuntimeError(f'无法关闭舵机 {failed_ids} 的扭矩: {failures[0][1]}') from failures[0][1]

    def read_positions_enc(
        self,
        servo_ids: Optional[List[int]] = None,
        *,
        timeout: float = 0.05,
    ) -> Dict[int, Optional[int]]:
        """Read raw encoder positions for the arm or a subset of its servos."""
        ids = self.ids if servo_ids is None else list(servo_ids)
        unknown = set(ids) - set(self.ids)
        if unknown:
            raise ValueError(f"Servo IDs do not belong to this arm: {sorted(unknown)}")
        errors = {}
        positions = self.bus.sync_read_positions(ids, timeout=timeout, errors=errors)
        self._remember_positions(positions, errors)
        return positions

    def _remember_positions(self, positions, errors):
        # The physical 12-bit range is wider than some configured write limits.
        # Keep valid raw readings (including the full rotary knob travel) unclipped.
        issues = []
        for sid, value in positions.items():
            if value is None:
                issues.append(f'ID {sid} 状态 0x{errors[sid]:02X}' if sid in errors
                              else f'ID {sid} 无有效响应')
            elif not 0 <= value <= 4095:
                issues.append(f'ID {sid} 编码器读数越界: {value}')
                positions[sid] = None
        self.last_positions_enc = positions.copy()
        self.last_read_issue = '，'.join(issues)

    def read_feedback(self, *, timeout: float = 0.05) -> Optional[tuple[list[float], tuple[JointTelemetry, ...]]]:
        """按本臂 ID 顺序返回同一周期的实测角度和遥测，缺任一舵机则丢弃整组。"""
        errors = {}
        blocks = self.bus.sync_read_feedback(self.ids, timeout=timeout, errors=errors)
        self._remember_positions(_positions(blocks), errors)
        if self.last_read_issue:
            return None
        angles, telemetry = [], []
        for sid in self.ids:
            position, speed, load, current = FEEDBACK_BLOCK.unpack(blocks[sid])
            angles.append(self.cal.enc_to_rad(sid, position))
            telemetry.append(JointTelemetry(
                self.cal.velocity_rad_s(sid, _signed_magnitude(speed, 15)),
                _signed_magnitude(current, 15) * CURRENT_MA_PER_COUNT,
                _signed_magnitude(load, 10) / 10,
            ))
        return angles, tuple(telemetry)

    def read_positions_rad(self, *, timeout: float = 0.05) -> Dict[int, Optional[float]]:
        """Read calibrated joint angles in radians."""
        enc = self.read_positions_enc(timeout=timeout)
        return self.cal.enc_dict_to_rad(enc)

    def write_positions_rad(self, rad_dict: Dict[int, float], speed: int = 500):
        """发送目标角度，rad_dict: {servo_id: rad}"""
        if any(type(sid) is not int or sid not in self.ids for sid in rad_dict):
            raise ValueError('目标舵机不属于当前机械臂')
        enc_dict = self.cal.rad_dict_to_enc(rad_dict)
        self.bus.sync_write_positions(enc_dict, speed=speed)
        return self.cal.enc_dict_to_rad(enc_dict)

    def read_as_list(self, *, timeout: float = 0.05) -> Optional[List[float]]:
        """
        按 self.ids 顺序返回角度列表（弧度），供 recorder 使用
        若任意关节读取失败则返回 None
        """
        pos = self.read_positions_rad(timeout=timeout)
        values = [pos.get(sid) for sid in self.ids]
        if any(v is None for v in values):
            return None
        return values  # type: ignore


# ---------------------------------------------------------------------------
# 工厂函数：从 config.yaml 创建实例
# ---------------------------------------------------------------------------

def load_from_config(config_path: Optional[str] = None, *, port: Optional[str] = None, config=None) -> tuple:
    """
    返回 (bus, executor_arm, controller_arm, mirror_map, clamp)
    executor_arm / controller_arm: ArmServos 实例
    mirror_map: {controller_id: executor_id}
    clamp: {controller_id: (min_rad, max_rad)}，可直接传给 MirrorController
    port: 可选，由界面传入以覆盖配置里的串口号。
    """
    cfg = config if config is not None else load_config(CONFIG_PATH if config_path is None else config_path)
    serial_cfg = cfg['serial']
    selected_port = serial_cfg['port'] if port is None else port
    cal = ServoCalibration(cfg['servo_calibration'])

    exec_ids = cfg['executor_servos']['ids']
    ctrl_ids = cfg['controller_servos']['ids']

    mirror_map, clamp = validate_arms(cfg, cal)

    bus = FeetechBus(selected_port, serial_cfg['baudrate'], serial_cfg['timeout'],
                     config=cfg, config_path=config_path or CONFIG_PATH)
    executor_arm = ArmServos(bus, exec_ids, cal)
    controller_arm = ArmServos(bus, ctrl_ids, cal)
    return bus, executor_arm, controller_arm, mirror_map, clamp
