"""
双相机采集与同步
- 两个线程各自采集，以 wall-clock 时间戳标记每帧
- 外部调用 grab() 获取当前最新帧（线程安全）
- 录制时调用 start_recording() / stop_recording() 写 mp4
"""

import cv2
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np


@dataclass
class CameraConfig:
    name: str            # 'chest' 或 'wrist'
    device_id: int       # cv2.VideoCapture index
    width: int
    height: int
    fps: int


@dataclass
class Frame:
    image: np.ndarray
    timestamp: float     # time.time()


class Camera:
    """单相机采集线程"""

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest: Optional[Frame] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # 录制
        self._writer: Optional[cv2.VideoWriter] = None
        self._recording = False

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def open(self):
        self._cap = cv2.VideoCapture(self.cfg.device_id)
        if not self._cap.isOpened():
            raise RuntimeError(f'[camera:{self.cfg.name}] 无法打开设备 {self.cfg.device_id}')
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS,          self.cfg.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)  # 减小缓冲，降低延迟

    def start(self):
        self.open()
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name=f'cam_{self.cfg.name}'
        )
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._writer:
            self._writer.release()
            self._writer = None
        if self._cap:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------
    # 采集线程
    # ------------------------------------------------------------------

    def _loop(self):
        while self._running:
            if self._cap is None:
                break
            ret, img = self._cap.read()
            if not ret:
                time.sleep(0.005)
                continue
            ts = time.time()
            frame = Frame(image=img, timestamp=ts)
            with self._lock:
                self._latest = frame
                if self._recording and self._writer:
                    self._writer.write(img)

    # ------------------------------------------------------------------
    # 外部接口
    # ------------------------------------------------------------------

    def grab(self) -> Optional[Frame]:
        """获取最新一帧（非阻塞）"""
        with self._lock:
            return self._latest

    def start_recording(self, path: str):
        """开始录制到 mp4 文件"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        with self._lock:
            self._writer = cv2.VideoWriter(
                path, fourcc, self.cfg.fps, (self.cfg.width, self.cfg.height)
            )
            self._recording = True

    def stop_recording(self):
        """停止录制，关闭文件"""
        with self._lock:
            self._recording = False
            if self._writer:
                self._writer.release()
                self._writer = None


# ---------------------------------------------------------------------------
# 双相机管理器
# ---------------------------------------------------------------------------

class DualCamera:
    """同时管理胸口和腕部两个相机"""

    def __init__(self, chest_cfg: CameraConfig, wrist_cfg: CameraConfig):
        self.chest = Camera(chest_cfg)
        self.wrist = Camera(wrist_cfg)

    def start(self):
        self.chest.start()
        self.wrist.start()

    def stop(self):
        self.chest.stop()
        self.wrist.stop()

    def grab_both(self) -> Tuple[Optional[Frame], Optional[Frame]]:
        """同时获取两路最新帧"""
        return self.chest.grab(), self.wrist.grab()

    def start_recording(self, chest_path: str, wrist_path: str):
        self.chest.start_recording(chest_path)
        self.wrist.start_recording(wrist_path)

    def stop_recording(self):
        self.chest.stop_recording()
        self.wrist.stop_recording()

    @property
    def is_ready(self) -> bool:
        """两路相机均已采到帧"""
        return self.chest.grab() is not None and self.wrist.grab() is not None


# ---------------------------------------------------------------------------
# 工厂函数：从 config dict 创建
# ---------------------------------------------------------------------------

def dual_camera_from_config(camera_cfg: dict) -> DualCamera:
    chest_cfg = CameraConfig(
        name='chest',
        device_id=camera_cfg['chest']['device_id'],
        width=camera_cfg['chest']['width'],
        height=camera_cfg['chest']['height'],
        fps=camera_cfg['chest']['fps'],
    )
    wrist_cfg = CameraConfig(
        name='wrist',
        device_id=camera_cfg['wrist']['device_id'],
        width=camera_cfg['wrist']['width'],
        height=camera_cfg['wrist']['height'],
        fps=camera_cfg['wrist']['fps'],
    )
    return DualCamera(chest_cfg, wrist_cfg)
