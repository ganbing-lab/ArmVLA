"""
双相机采集与同步
- 两个线程各自采集，以 time.perf_counter() 时间戳标记每帧
- 外部调用 grab() 获取当前最新帧（线程安全）
- 录制时逐帧写 mp4，同时把每帧时间戳写进 sidecar CSV（chest_frames.csv /
  wrist_frames.csv）。后续转换按时间戳把视频帧和关节数据做最近邻匹配，
  不再假设“帧号一一对应”。

sidecar 格式：
    frame_index,timestamp
    0,0.000000
    1,0.033412
    ...
timestamp 为相对 episode 起始时刻的秒数（与 joints.csv 同一时钟）。
"""

import csv
import os
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import camera_modes as modes


@dataclass
class CameraConfig:
    name: str            # 'chest' 或 'wrist'
    device_id: int       # cv2.VideoCapture index
    width: int
    height: int
    fps: int
    rotate_180: bool = False
    auto_resolution: bool = False


@dataclass
class Frame:
    image: np.ndarray
    timestamp: float     # time.perf_counter()


class Camera:
    """单相机采集线程"""

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.modes = {}
        self.measured_fps = 0.
        self._samples = None
        self._write_lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest: Optional[Frame] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # 录制
        self._writer: Optional[cv2.VideoWriter] = None
        self._recording = False
        self._ts_file = None
        self._ts_writer = None
        self._start_epoch: float = 0.0
        self._frame_count: int = 0
        self._frame_timestamps: List[float] = []
        self._video_path: Optional[str] = None
        self._recording_error: Optional[Exception] = None

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def open(self):
        self._cap = modes.capture(self.cfg.device_id)
        modes.configure(self._cap, (self.cfg.width, self.cfg.height), self.cfg.fps)

    def begin_sample(self):
        with self._lock:
            self._samples = []

    def end_sample(self, start, end):
        with self._lock:
            samples, self._samples = self._samples, None
        samples = [(ts, ok) for ts, ok in samples if start <= ts <= end]
        if not samples or not all(ok for _, ok in samples):
            self.measured_fps = 0.
            return False
        self.measured_fps, stable = modes.measure(
            [ts for ts, _ in samples], start, end, self.cfg.fps)
        return stable

    def start(self):
        if self._thread and self._thread.is_alive():
            raise RuntimeError("相机线程尚未退出")
        self._latest = None
        self._samples = None
        try:
            self.open()
        except Exception:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            raise
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name=f'cam_{self.cfg.name}'
        )
        try:
            self._thread.start()
        except Exception:
            self._thread = None
            self._running = False
            self._cap.release()
            self._cap = None
            raise

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                raise TimeoutError(f"{self.cfg.name} 相机线程未退出")
            self._thread = None
        self._samples = None
        self._latest = None
        try:
            self.stop_recording()
        finally:
            if self._cap is not None:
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
            ts = time.perf_counter()
            if self.cfg.rotate_180:
                img = cv2.rotate(img, cv2.ROTATE_180)
            frame = Frame(image=img, timestamp=ts)
            with self._lock:
                self._latest = frame
                if self._samples is not None:
                    valid = img.shape == (self.cfg.height, self.cfg.width, 3) and img.dtype == np.uint8
                    self._samples.append((ts, valid))
            if self._recording:
                with self._write_lock:
                    self._write_frame(frame)

    def _write_frame(self, frame: Frame):
        """调用方需持有 self._write_lock。"""
        if not self._recording or frame.timestamp < self._start_epoch:
            return
        expected_shape = (self.cfg.height, self.cfg.width, 3)
        if frame.image.shape != expected_shape or frame.image.dtype != np.uint8:
            return
        try:
            self._writer.write(frame.image)
            self._record_frame_timestamp(frame.timestamp)
        except Exception as error:
            self._recording_error = error
            self._recording = False

    def _record_frame_timestamp(self, ts: float):
        """调用方需持有 self._write_lock"""
        idx = self._frame_count
        self._frame_count += 1
        rel = ts - self._start_epoch
        self._frame_timestamps.append(rel)
        if self._ts_writer is not None:
            self._ts_writer.writerow([idx, f'{rel:.6f}'])
            # 定期落盘，异常退出也保留大部分时间戳
            if idx % 30 == 0 and self._ts_file is not None:
                self._ts_file.flush()

    # ------------------------------------------------------------------
    # 外部接口
    # ------------------------------------------------------------------

    def grab(self) -> Optional[Frame]:
        """获取最新一帧（非阻塞）"""
        with self._lock:
            return self._latest

    @property
    def frame_count(self) -> int:
        """本次录制已写入视频的帧数"""
        return self._frame_count

    @property
    def frame_timestamps(self) -> List[float]:
        """本次录制每帧的相对时间戳（秒）"""
        return list(self._frame_timestamps)

    def start_recording(
        self,
        path: str,
        timestamps_path: Optional[str] = None,
        start_epoch: Optional[float] = None,
    ):
        """开始录制到 mp4，可选写逐帧时间戳 sidecar"""
        with self._write_lock, ExitStack() as cleanup:
            if self._writer is not None or self._ts_file is not None:
                raise RuntimeError(f'[camera:{self.cfg.name}] 请先结束本次录制')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(path, fourcc, self.cfg.fps, (self.cfg.width, self.cfg.height))
            cleanup.callback(writer.release)
            if not writer.isOpened():
                raise RuntimeError(
                    f'[camera:{self.cfg.name}] 无法创建视频文件 {path}'
                    f'（检查分辨率 {self.cfg.width}x{self.cfg.height} 与编码器）'
                )

            ts_file = ts_writer = None
            if timestamps_path:
                ts_file = cleanup.enter_context(
                    open(timestamps_path, 'w', newline='', encoding='utf-8')
                )
                ts_writer = csv.writer(ts_file)
                ts_writer.writerow(['frame_index', 'timestamp'])
                ts_file.flush()

            self._writer = writer
            self._ts_file = ts_file
            self._ts_writer = ts_writer
            self._video_path = path
            self._recording_error = None
            self._frame_count = 0
            self._frame_timestamps = []
            self._start_epoch = (
                start_epoch if start_epoch is not None else time.perf_counter()
            )
            self._recording = True
            cleanup.pop_all()

    def stop_recording(self, *, validate: bool = True):
        """停止录制，关闭视频与时间戳文件。"""
        if self._finish_recording() and validate:
            self._validate_video()

    def _pause_recording(self):
        # Close admission immediately, even when a previous write is stuck.
        # _finish_recording must still acquire the lock before releasing handles.
        self._recording = False

    WRITE_WAIT = 1.0

    def _finish_recording(self) -> bool:
        self._pause_recording()
        if not self._write_lock.acquire(timeout=self.WRITE_WAIT):
            raise TimeoutError(f'{self.cfg.name} 写帧未结束，请重试停止')
        try:
            self._recording = False
            if self._writer is None and self._ts_file is None:
                return False
            errors = []
            if self._writer is not None:
                try:
                    self._writer.release()
                except Exception as exc:
                    errors.append(f'{self.cfg.name} 视频封装失败: {exc}')
                else:
                    self._writer = None
            if self._ts_file is not None:
                try:
                    self._ts_file.close()
                except Exception as exc:
                    errors.append(f'{self.cfg.name} 时间戳文件关闭失败: {exc}')
                    if self._ts_file.closed:
                        self._ts_file = self._ts_writer = None
                else:
                    self._ts_file = self._ts_writer = None
            if errors:
                failure = RuntimeError(errors[0])
                for detail in errors[1:]:
                    failure.add_note(detail)
                raise failure
            return True
        finally:
            self._write_lock.release()

    def _validate_video(self):
        if self._recording_error is not None:
            raise RuntimeError(f'[camera:{self.cfg.name}] 录制写入失败: {self._recording_error}') from self._recording_error
        if self._frame_count == 0:
            raise RuntimeError(f'[camera:{self.cfg.name}] 没有录制到有效视频帧')

        # 容器声明的帧数不一定可解码；在收尾线程中逐帧核对。
        video = cv2.VideoCapture(self._video_path)
        try:
            count = 0
            if video.isOpened():
                while count <= self._frame_count and video.read()[0]:
                    count += 1
        finally:
            video.release()
        if count != self._frame_count:
            raise RuntimeError(
                f'[camera:{self.cfg.name}] 视频帧数 {count:g} 与时间戳数 {self._frame_count} 不一致'
            )


# ---------------------------------------------------------------------------
# 双相机管理器
# ---------------------------------------------------------------------------

def timestamps_path_for(video_path: str) -> str:
    """chest.mp4 → chest_frames.csv"""
    root, _ = os.path.splitext(video_path)
    return root + '_frames.csv'


class DualCamera:
    """同时管理胸口和腕部两个相机"""

    def __init__(self, chest_cfg: CameraConfig, wrist_cfg: CameraConfig):
        self.chest = Camera(chest_cfg)
        self.wrist = Camera(wrist_cfg)
        self.cancel = threading.Event()
        self.progress = ''

    def detect(self, *, auto_only=False):
        for cam in (self.chest, self.wrist):
            if auto_only and not cam.cfg.auto_resolution:
                continue
            self._check_cancel()
            self.progress = f'正在检测设备 {cam.cfg.device_id} 支持的分辨率…'
            cam.modes = modes.detect(cam.cfg, self.cancel)

    def _check_cancel(self):
        if self.cancel.is_set():
            raise InterruptedError('已取消相机检测')

    def _test_pair(self):
        cameras = (self.chest, self.wrist)
        for cam in cameras:
            self._check_cancel()
            cam.start()
        # 两路都已启动后预热，再在同一时间段采样。通过后保留原采集线程。
        self.cancel.wait(0.6)
        self._check_cancel()
        for cam in cameras:
            cam.begin_sample()
        start = time.perf_counter()
        self.cancel.wait(2.0)
        end = time.perf_counter()
        passed = [cam.end_sample(start, end) for cam in cameras]
        self._check_cancel()
        return all(passed)

    def start(self):
        cameras = (self.chest, self.wrist)
        self.detect(auto_only=True)
        pairs = modes.combinations(cameras)
        last_error = ''
        blocked = set()
        for i, pair in enumerate(pairs, 1):
            self._check_cancel()
            if pair[0] in blocked:
                continue
            for cam, (width, height) in zip(cameras, pair):
                cam.cfg.width, cam.cfg.height = width, height
            sizes = ' / '.join(f'{w}×{h}' for w, h in pair)
            self.progress = f'双路测速 {i}/{len(pairs)}  胸口 / 腕部  {sizes}'
            try:
                if self._test_pair():
                    return
                last_error = ' / '.join(
                    f'{cam.measured_fps:.1f} FPS（目标 {cam.cfg.fps}）'
                    if cam.measured_fps else '无有效画面或尺寸不符' for cam in cameras)
            except modes.CameraOpenError as error:
                if error.device_id == self.chest.cfg.device_id:
                    raise
                # 第二路尚未设置尺寸即打开失败。释放两路，换第一路的档位再试。
                blocked.add(pair[0])
                last_error = str(error)
            except cv2.error as error:
                last_error = str(error)
            self.stop()
        raise RuntimeError(f'没有满足要求的双路组合，最后测试 {sizes}：{last_error}。'
                           '请检查设备或手动选择较低分辨率。')

    def stop(self):
        try:
            self.stop_recording()
        finally:
            try:
                self.chest.stop()
            finally:
                self.wrist.stop()

    def grab_both(self) -> Tuple[Optional[Frame], Optional[Frame]]:
        """同时获取两路最新帧"""
        return self.chest.grab(), self.wrist.grab()

    def start_recording(
        self,
        chest_path: str,
        wrist_path: str,
        start_epoch: Optional[float] = None,
    ):
        self.chest.start_recording(
            chest_path, timestamps_path_for(chest_path), start_epoch
        )
        try:
            self.wrist.start_recording(
                wrist_path, timestamps_path_for(wrist_path), start_epoch
            )
        except Exception as exc:
            try:
                self.chest.stop_recording(validate=False)
            except Exception as cleanup:
                exc.add_note(f'胸口相机回滚失败: {cleanup}')
            raise

    def pause_recording(self):
        self.chest._pause_recording()
        self.wrist._pause_recording()

    def stop_recording(self):
        self.pause_recording()
        finished, errors = [], []
        for camera in (self.chest, self.wrist):
            try:
                if camera._finish_recording():
                    finished.append(camera)
            except Exception as exc:
                errors.append(exc)
        for camera in finished:
            try:
                camera._validate_video()
            except Exception as exc:
                errors.append(RuntimeError(f'{camera.cfg.name} 视频校验失败: {exc}'))
        if errors:
            first, *others = errors
            for error in others:
                first.add_note(str(error))
                for detail in getattr(error, '__notes__', []):
                    first.add_note(detail)
            raise first

    @property
    def frame_counts(self) -> dict:
        return {'chest': self.chest.frame_count, 'wrist': self.wrist.frame_count}

    @property
    def pending_writes(self) -> bool:
        return any(cam._writer is not None or cam._ts_file is not None
                   for cam in (self.chest, self.wrist))

    @property
    def recording_error(self):
        for camera in (self.chest, self.wrist):
            if camera._recording_error is not None:
                return f'{camera.cfg.name} 写帧失败: {camera._recording_error}'
        return None

    @property
    def is_ready(self) -> bool:
        """两路相机均已采到帧"""
        return all(frame is not None and time.perf_counter() - frame.timestamp <= 0.5
                   for frame in self.grab_both())


# ---------------------------------------------------------------------------
# 工厂函数：从 config dict 创建
# ---------------------------------------------------------------------------

def dual_camera_from_config(camera_cfg: dict) -> DualCamera:
    def camera_config(name: str) -> CameraConfig:
        cfg = camera_cfg[name]
        rotate = cfg.get('rotate_180', False)
        if not isinstance(rotate, bool):
            raise ValueError(f'cameras.{name}.rotate_180 必须为 true 或 false')
        auto = cfg.get('auto_resolution', False)
        if not isinstance(auto, bool):
            raise ValueError(f'cameras.{name}.auto_resolution 必须为 true 或 false')
        if not modes.recordable((cfg['width'], cfg['height'])) or cfg['fps'] <= 0:
            raise ValueError(f'{name} 分辨率必须为正偶数，帧率必须大于零')
        return CameraConfig(
            name=name, device_id=cfg['device_id'], width=cfg['width'],
            height=cfg['height'], fps=cfg['fps'], rotate_180=rotate, auto_resolution=auto,
        )

    return DualCamera(camera_config('chest'), camera_config('wrist'))
