"""
操控臂 → 执行臂实时镜像控制
- 以 50Hz 轮询操控臂关节角度
- 映射后写入执行臂
- 支持对指定关节做角度钳位（如操控臂11/12为180度但只用中间90度）
- 线程安全，可随时暂停/恢复
"""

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

    使用方式：
        mirror = MirrorController(executor_arm, controller_arm, mirror_map,
                                  clamp={11: (-0.7854, 0.7854), 12: (-0.7854, 0.7854)},
                                  hz=50)
        mirror.start()
        angles = mirror.last_executor_rad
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
        on_error: Optional[Callable[[Exception], None]] = None,
    ):
        self.executor_arm   = executor_arm
        self.controller_arm = controller_arm
        self.mirror_map     = mirror_map
        self.clamp          = clamp or {}
        self.interval       = 1.0 / hz
        self.speed          = speed
        self.on_error       = on_error

        self._running   = False
        self._paused    = False
        self._thread: Optional[threading.Thread] = None
        self._lock      = threading.Lock()

        self._last_executor_rad: Optional[List[float]] = None
        self._last_ts: float = 0.0

    # ------------------------------------------------------------------
    # 公开属性
    # ------------------------------------------------------------------

    @property
    def last_executor_rad(self) -> Optional[List[float]]:
        """执行臂最新关节角度列表（弧度），按 executor_arm.ids 顺序"""
        with self._lock:
            return list(self._last_executor_rad) if self._last_executor_rad else None

    @property
    def last_timestamp(self) -> float:
        with self._lock:
            return self._last_ts

    # ------------------------------------------------------------------
    # 控制
    # ------------------------------------------------------------------

    def start(self):
        """启动镜像线程（操控臂已扭矩关闭，执行臂已扭矩开启）"""
        if self._running:
            return
        self._running = True
        self._paused  = False
        self._thread  = threading.Thread(target=self._loop, daemon=True, name='mirror')
        self._thread.start()

    def stop(self):
        """停止镜像线程"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def pause(self):
        """暂停发送指令（线程继续运行，但不写执行臂，仍更新 last_executor_rad）"""
        self._paused = True

    def resume(self):
        self._paused = False

    # ------------------------------------------------------------------
    # 内部循环
    # ------------------------------------------------------------------

    def _loop(self):
        while self._running:
            t0 = time.monotonic()
            try:
                self._tick()
            except Exception as e:
                if self.on_error:
                    self.on_error(e)
                else:
                    print(f'[mirror] error: {e}')
            # 精确睡眠：剩余时间
            elapsed = time.monotonic() - t0
            sleep_t = self.interval - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

    def _tick(self):
        # 1. 读操控臂角度
        ctrl_rad = self.controller_arm.read_positions_rad()
        if any(v is None for v in ctrl_rad.values()):
            return  # 读取失败，跳过本帧

        # 2. 按 mirror_map 映射到执行臂ID，并应用钳位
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

        # 3. 更新最新执行臂状态（按 executor_arm.ids 顺序）
        ordered = [exec_target.get(sid) for sid in self.executor_arm.ids]
        if not any(v is None for v in ordered):
            with self._lock:
                self._last_executor_rad = ordered  # type: ignore
                self._last_ts = time.time()

        # 4. 若未暂停，写执行臂
        if not self._paused and exec_target:
            self.executor_arm.write_positions_rad(exec_target, speed=self.speed)
