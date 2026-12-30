"""
操控臂 → 执行臂实时镜像控制
- 以 50Hz 轮询操控臂关节角度，映射后写入执行臂
- 同时回读执行臂实际位置、速度、电流和负载
- 支持对指定关节做角度钳位（如操控臂11/12为180度但只用中间90度）
- 线程安全，可随时暂停/恢复

时间戳统一使用 sample_clock()，便于与视频帧时间戳做相对对齐。
"""

from ..services.session import Cycle, SampleChannel
from time import perf_counter as sample_clock
import threading
import time
from typing import Dict, Optional, Callable, List, Tuple

from .servo import ArmServos


class MirrorController:
    """
    操控臂→执行臂镜像控制器

    clamp: {controller_servo_id: (min_rad, max_rad)}
        超出范围的角度将被钳位后再传给执行臂。
        用于操控臂行程大于执行臂的情况（如11/12为180度但执行臂只有90度）。

    read_feedback: 是否在每个控制周期回读执行臂实际位置。
        开启时录制编码器数据，关闭时录制映射后的指令目标供调试。

    使用方式：
        mirror = MirrorController(executor_arm, controller_arm, mirror_map,
                                  clamp={11: (-0.7854, 0.7854), 12: (-0.7854, 0.7854)},
                                  hz=50)
        mirror.start()
        ts, angles = mirror.last_sample
        mirror.stop()
    """

    def __init__(
        self,
        executor_arm: ArmServos,
        controller_arm: ArmServos,
        mirror_map: Dict[int, int],
        clamp: Optional[Dict[int, Tuple[float, float]]] = None,
        hz: float = 50.0,
        speed: int = 500,
        read_feedback: bool = True,
        on_error: Optional[Callable[[Exception], None]] = None,
        gripper_control: Optional[dict] = None,
        *, clock: Optional[Callable[[], float]] = None,
    ):
        self.executor_arm   = executor_arm
        self.controller_arm = controller_arm
        self.mirror_map     = mirror_map
        self.clamp          = clamp or {}
        self.interval       = 1.0 / hz
        self.speed          = speed
        self.read_feedback  = read_feedback
        self.on_error       = on_error
        self.gripper_control = gripper_control
        self._close_lead = (gripper_control or {}).get('max_close_lead_enc')
        if self._close_lead is not None and (type(self._close_lead) is not int or self._close_lead <= 0):
            raise ValueError('max_close_lead_enc must be a positive integer')
        self._gripper_actual_enc = None
        self._feedback_issue = ''

        self._clock = clock if clock is not None else lambda: sample_clock()
        self.samples = SampleChannel()
        self.fault = None
        self._running   = False
        self._paused    = False
        self._thread: Optional[threading.Thread] = None
        self._lock      = threading.Lock()

        # 指令目标（写给定执行臂的值）
        self._last_command_rad: Optional[List[float]] = None
        self._last_command_ts: float = 0.0

        # 执行臂实际位置（编码器回读）
        self._last_actual_rad: Optional[List[float]] = None
        self._last_actual_ts: float = 0.0
        self._last_telemetry = None
        self._last_gripper_knob_enc: Optional[int] = None
        self._gripper_target_enc: Optional[float] = None

    # ------------------------------------------------------------------
    # 公开属性
    # ------------------------------------------------------------------

    @property
    def last_executor_rad(self) -> Optional[List[float]]:
        """执行臂最新【指令目标】角度（rad），按 executor_arm.ids 顺序

        注意：这是“要求执行臂到达”的值，不是执行臂实际角度。
        要实际角度请用 last_actual_rad。
        """
        with self._lock:
            return list(self._last_command_rad) if self._last_command_rad else None

    @property
    def last_command_rad(self) -> Optional[List[float]]:
        """同 last_executor_rad，语义更明确"""
        return self.last_executor_rad

    @property
    def last_command_timestamp(self) -> float:
        with self._lock:
            return self._last_command_ts

    @property
    def last_actual_rad(self) -> Optional[List[float]]:
        """执行臂最新【实际】角度（rad），按 executor_arm.ids 顺序

        来自执行臂编码器回读，read_feedback=False 或尚未回读成功时为 None。
        """
        with self._lock:
            return list(self._last_actual_rad) if self._last_actual_rad else None

    @property
    def last_actual_timestamp(self) -> float:
        """上次实际角度采样时刻（sample_clock()）"""
        with self._lock:
            return self._last_actual_ts

    @property
    def joint_sample_source(self) -> str:
        return 'encoder' if self.read_feedback else 'command'

    @property
    def last_readout(self):
        """UI snapshot of the same cycle, one row per joint. Debug mode has angles only."""
        with self._lock:
            if not self.read_feedback:
                return tuple((angle,) for angle in (self._last_command_rad or ()))
            if self._last_telemetry is None:
                return ()
            return tuple((angle, *values) for angle, values in
                         zip(self._last_actual_rad, self._last_telemetry, strict=True))

    @property
    def last_sample(self) -> Optional[Tuple[float, List[float]]]:
        """原子读取录制用的 (采样时刻 perf_counter, 关节角度)。"""
        with self._lock:
            if self.read_feedback:
                timestamp, angles = self._last_actual_ts, self._last_actual_rad
            else:
                timestamp, angles = self._last_command_ts, self._last_command_rad
            return (timestamp, list(angles)) if angles is not None else None

    # ------------------------------------------------------------------
    # 控制
    # ------------------------------------------------------------------

    def start(self):
        """启动镜像线程（操控臂已扭矩关闭，执行臂已扭矩开启）"""
        if self.fault:
            raise RuntimeError("故障已锁定，请断开并重新连接") from self.fault
        if self._running:
            return
        if self._thread and self._thread.is_alive():
            raise RuntimeError("上次镜像尚未停止")
        with self._lock:
            self._last_actual_rad = self._last_command_rad = self._last_telemetry = None
        self.started_at = self._clock()
        self._gripper_actual_enc = None
        self._last_gripper_knob_enc = None
        self._gripper_target_enc = None
        self._running = True
        self._paused  = False
        self._thread  = threading.Thread(target=self._loop, daemon=True, name='mirror')
        try:
            self._thread.start()
        except Exception:
            self._running = False
            self._thread = None
            raise

    def stop(self):
        """停止镜像线程"""
        self._paused = True
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                self.fault = TimeoutError("镜像线程未退出，请重试断开")
                raise self.fault
        self._thread = None

    def pause(self):
        """暂停发送指令（线程继续运行，仍更新实际角度）"""
        self._paused = True

    def resume(self):
        if self.fault:
            raise RuntimeError("故障已锁定，请断开并重新连接") from self.fault
        self._paused = False

    # ------------------------------------------------------------------
    # 内部循环
    # ------------------------------------------------------------------

    def _loop(self):
        misses = 0
        while self._running:
            t0 = time.perf_counter()
            try:
                complete = self._tick(deadline=t0 + self.interval)
                misses = 0 if complete or self._paused else misses + 1
                if misses >= 3:
                    raise RuntimeError(f"连续三个控制周期缺少完整反馈：{self._feedback_issue}")
            except Exception as e:
                self._paused = True
                self._running = False
                self.fault = e
                if self.on_error:
                    self.on_error(e)
                else:
                    print(f'[mirror] error: {e}')
            # 精确睡眠：剩余时间
            elapsed = time.perf_counter() - t0
            sleep_t = self.interval - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

    def _tick(self, deadline: Optional[float] = None):
        if deadline is None:
            deadline = time.perf_counter() + self.interval
        # Keep raw encoder counts so circular knob wrap can be treated as a delta.
        ctrl_enc = self.controller_arm.read_positions_enc()
        controller_time = self._clock()
        if self._running and controller_time - (self.last_sample or (self.started_at,))[0] > max(0.25, 3 * self.interval):
            raise TimeoutError("关节反馈过期")
        sent = False
        actual = telemetry = None
        ctrl_rad = self.controller_arm.cal.enc_dict_to_rad(ctrl_enc)
        if all(ctrl_rad.get(i) is not None for i in self.controller_arm.ids):
            self._update_gripper_target(ctrl_enc)
            sent = self._apply_mirror(ctrl_rad)

        self._feedback_issue = ''
        if not sent:
            self._feedback_issue = (self.controller_arm.last_read_issue or
                                    self.executor_arm.last_read_issue or '未发送完整指令')
        self._gripper_actual_enc = None
        # 2. 回读执行臂实际位置（录制/界面使用）
        # 两臂共用串口，回读最多使用本周期剩余时间，且不会等待完整的串口超时。
        remaining = deadline - time.perf_counter()
        if self.read_feedback and remaining > 0:
            feedback = self.executor_arm.read_feedback(timeout=remaining)
            if feedback is not None:
                actual, telemetry = feedback
                if self._close_lead is not None:
                    sid = int(self.gripper_control['executor_servo_id'])
                    self._gripper_actual_enc = self.executor_arm.last_positions_enc[sid]
                ts = self._clock()
                with self._lock:
                    self._last_actual_rad = actual
                    self._last_telemetry = telemetry
                    self._last_actual_ts = ts

        if sent and self.read_feedback and actual is None:
            self._feedback_issue = (self.executor_arm.last_read_issue if remaining > 0
                                    else '执行臂回读时间不足')
        if not sent or (self.read_feedback and actual is None):
            return False
        self.samples.publish(Cycle(
            ts if self.read_feedback else self._last_command_ts,
            tuple(actual if self.read_feedback else self._last_command_rad),
            self._last_command_ts, tuple(self._last_command_rad),
            controller_time, tuple(ctrl_rad[i] for i in self.controller_arm.ids),
            telemetry=telemetry,
        ))
        return True

    def _update_gripper_target(self, ctrl_enc: Dict[int, Optional[int]]):
        if not self.gripper_control:
            return

        knob_id = int(self.gripper_control['controller_servo_id'])
        gripper_id = int(self.gripper_control['executor_servo_id'])
        knob_enc = ctrl_enc.get(knob_id)
        if knob_enc is None:
            return

        min_enc, max_enc = self.executor_arm.cal.encoder_limits(gripper_id)
        if self._gripper_target_enc is None:
            current = self.executor_arm.read_positions_enc([gripper_id]).get(gripper_id)
            if current is None:
                return
            self._gripper_target_enc = float(max(min_enc, min(max_enc, current)))
            self._last_gripper_knob_enc = knob_enc
            return

        delta = knob_enc - self._last_gripper_knob_enc
        self._last_gripper_knob_enc = knob_enc
        period = int(self.gripper_control.get('encoder_period', 4096))
        if period <= 1:
            raise ValueError("encoder_period must exceed one")
        if delta > period / 2:
            delta -= period
        elif delta < -period / 2:
            delta += period

        counts_per_turn = int(self.gripper_control.get('controller_counts_per_turn', 4096))
        if counts_per_turn <= 0:
            raise ValueError('controller_counts_per_turn must be positive')
        direction = 1.0 if self.gripper_control.get('increasing_opens', True) else -1.0
        gripper_span = max_enc - min_enc
        target = self._gripper_target_enc + direction * delta * gripper_span / counts_per_turn
        if self.read_feedback and self._close_lead is not None and target < self._gripper_target_enc:
            # 只限制新增闭合量，不因反馈滞后主动松爪；丢帧时也不继续加压。
            floor = self._gripper_target_enc
            if self._gripper_actual_enc is not None:
                floor = min(floor, self._gripper_actual_enc - self._close_lead)
            target = max(target, floor)
        self._gripper_target_enc = float(max(min_enc, min(max_enc, target)))

    def _apply_mirror(self, ctrl_rad: Dict[int, Optional[float]]):
        """按 mirror_map 映射、钳位，并写执行臂"""
        exec_target: Dict[int, float] = {}
        for ctrl_id, exec_id in self.mirror_map.items():
            val = ctrl_rad.get(ctrl_id)
            if val is None:
                continue
            # 钳位（如操控臂11/12超出±45°部分截断）
            if ctrl_id in self.clamp:
                lo, hi = self.clamp[ctrl_id]
                val = max(lo, min(hi, val))
            exec_target[exec_id] = val

        # Apply the accumulated knob delta, not its absolute encoder position.
        if self.gripper_control:
            exec_id = int(self.gripper_control['executor_servo_id'])
            if self._gripper_target_enc is not None:
                exec_target[exec_id] = self.executor_arm.cal.enc_to_rad(
                    exec_id, round(self._gripper_target_enc)
                )

        if self._paused or not all(i in exec_target for i in self.executor_arm.ids):
            return False
        applied = self.executor_arm.write_positions_rad(exec_target, speed=self.speed)
        target = applied if applied is not None else exec_target
        with self._lock:
            self._last_command_rad = [target[i] for i in self.executor_arm.ids]
            self._last_command_ts = self._clock()
        return True
