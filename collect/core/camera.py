"""
多相机采集与同步
- 每路相机独立采集，以 time.perf_counter() 时间戳标记每帧
- 外部调用 grab() 获取当前最新帧（线程安全）
- 录制时逐帧写 mp4，同时把每帧时间戳写进 sidecar CSV（<name>_frames.csv）。后续转换按时间戳把视频帧和关节数据做最近邻匹配，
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
from typing import List, Optional

from ..camera_schema import camera_names

import cv2
import numpy as np

from . import camera_modes as modes


@dataclass
class CameraConfig:
    name: str            # 配置中的视角名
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
# 多相机管理器
# ---------------------------------------------------------------------------

def timestamps_path_for(video_path: str) -> str:
    """chest.mp4 → chest_frames.csv"""
    root, _ = os.path.splitext(video_path)
    return root + '_frames.csv'


class CameraGroup:
    """Own every device for one capture session, keyed by its stable view name."""

    def __init__(self, configs: dict[str, CameraConfig]):
        camera_names(list(configs))
        self.devices = {name: Camera(cfg) for name, cfg in configs.items()}
        self.cancel = threading.Event()
        self.progress = ''

    def detect(self, *, auto_only=False):
        for cam in self.devices.values():
            if auto_only and not cam.cfg.auto_resolution:
                continue
            self._check_cancel()
            self.progress = f'正在检测设备 {cam.cfg.device_id} 支持的分辨率…'
            cam.modes = modes.detect(cam.cfg, self.cancel)
            self._check_cancel()

    def _check_cancel(self):
        if self.cancel.is_set():
            raise InterruptedError('已取消相机检测')

    def _test_combination(self):
        cameras = self.devices.values()
        for cam in cameras:
            self._check_cancel()
            cam.start()
        # 全部相机启动后预热，再在同一时间段采样。通过后保留原采集线程。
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
        cameras = list(self.devices.values())
        self.detect(auto_only=True)
        blocked = set()
        last_error = ''
        for attempt, sizes in enumerate(modes.combinations(cameras, blocked), 1):
            self._check_cancel()
            for cam, (width, height) in zip(cameras, sizes):
                cam.cfg.width, cam.cfg.height = width, height
            summary = ' / '.join(f'{cam.cfg.name} {w}×{h}' for cam, (w, h) in zip(cameras, sizes))
            self.progress = f'{len(cameras)} 路测速 · 第 {attempt} 组  {summary}'
            try:
                if self._test_combination():
                    return
                last_error = ' / '.join(
                    f'{cam.cfg.name} {cam.measured_fps:.1f} FPS（目标 {cam.cfg.fps}）'
                    if cam.measured_fps else f'{cam.cfg.name} 无有效画面或尺寸不符'
                    for cam in cameras)
            except modes.CameraOpenError as error:
                # Opening happens before setting this camera's size. Only the
                # preceding devices can affect the bandwidth available to it.
                index = next(i for i, cam in enumerate(cameras) if cam.cfg.device_id == error.device_id)
                self.stop()
                if index == 0:
                    raise
                blocked.add(sizes[:index])
                last_error = str(error)
                continue
            except cv2.error as error:
                last_error = str(error)
            except Exception as exc:
                try:
                    self.stop()
                except Exception as cleanup:
                    exc.add_note(f'相机启动回滚失败: {cleanup}')
                raise
            self.stop()
        raise RuntimeError(f'没有满足要求的分辨率组合，最后测试 {summary}：{last_error}。'
                           '请检查设备或手动选择较低分辨率。')

    def stop(self):
        # Even if a driver times out, try all other devices and retain failed handles.
        with ExitStack() as cleanup:
            for camera in reversed(self.devices.values()):
                cleanup.callback(camera.stop)
            self.stop_recording()

    def start_episode(self, directory, start_epoch):
        self._start_writers({name: os.path.join(directory, f'{name}.mp4')
                             for name in self.devices}, start_epoch)

    def _start_writers(self, paths, start_epoch):
        if self.pending_writes:
            raise RuntimeError('请先结束上次录制')
        try:
            for name, camera in self.devices.items():
                path = paths[name]
                camera.start_recording(path, timestamps_path_for(path), start_epoch)
        except Exception as exc:
            self.pause_recording()
            for name, camera in self.devices.items():
                try:
                    camera.stop_recording(validate=False)
                except Exception as cleanup:
                    exc.add_note(f'{name} 相机回滚失败: {cleanup}')
            raise

    def pause_recording(self):
        for camera in self.devices.values():
            camera._pause_recording()

    def stop_recording(self):
        self.pause_recording()
        finished, errors = [], []
        for camera in self.devices.values():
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
        return {name: cam.frame_count for name, cam in self.devices.items()}

    @property
    def pending_writes(self) -> bool:
        return any(cam._writer is not None or cam._ts_file is not None
                   for cam in self.devices.values())

    @property
    def recording_error(self):
        for camera in self.devices.values():
            if camera._recording_error is not None:
                return f'{camera.cfg.name} 写帧失败: {camera._recording_error}'
        return None

    @property
    def readiness_error(self):
        for name, cam in self.devices.items():
            frame = cam.grab()
            if frame is None or time.perf_counter() - frame.timestamp > 0.5:
                return f'{name} 相机画面缺失或过期'
            if frame.image.shape != (cam.cfg.height, cam.cfg.width, 3) or frame.image.dtype != np.uint8:
                return (f'{name} 图像格式或分辨率不符，实际 {frame.image.shape}，'
                        f'需要 {cam.cfg.width}×{cam.cfg.height} 三通道 uint8')
        return None

    @property
    def is_ready(self) -> bool:
        return self.readiness_error is None


def _camera_configs(camera_cfg: dict) -> dict[str, CameraConfig]:
    if not isinstance(camera_cfg, dict):
        raise ValueError('cameras 必须是以视角名为键的映射')
    configs = {}
    devices = set()
    for name in camera_names(list(camera_cfg)):
        cfg = camera_cfg[name]
        if not isinstance(cfg, dict):
            raise ValueError(f'cameras.{name} 必须是映射')
        for field in ('device_id', 'width', 'height', 'fps'):
            value = cfg.get(field)
            if type(value) is not int or value < (0 if field == 'device_id' else 1):
                raise ValueError(f'cameras.{name}.{field} 无效')
        if not modes.recordable((cfg['width'], cfg['height'])):
            raise ValueError(f'cameras.{name} 视频宽高必须为偶数')
        if cfg['device_id'] in devices:
            raise ValueError(f'cameras.{name} 设备编号重复')
        devices.add(cfg['device_id'])
        rotate = cfg.get('rotate_180', False)
        if not isinstance(rotate, bool):
            raise ValueError(f'cameras.{name}.rotate_180 必须为 true 或 false')
        auto = cfg.get('auto_resolution', False)
        if not isinstance(auto, bool):
            raise ValueError(f'cameras.{name}.auto_resolution 必须为 true 或 false')
        configs[name] = CameraConfig(
            name=name, device_id=cfg['device_id'], width=cfg['width'],
            height=cfg['height'], fps=cfg['fps'], rotate_180=rotate, auto_resolution=auto,
        )
    return configs


def cameras_from_config(camera_cfg: dict) -> CameraGroup:
    return CameraGroup(_camera_configs(camera_cfg))


class DualCamera(CameraGroup):
    """Compatibility for callers using the original two-device API."""

    def __init__(self, chest_cfg: CameraConfig, wrist_cfg: CameraConfig):
        super().__init__({'chest': chest_cfg, 'wrist': wrist_cfg})
        self.chest, self.wrist = self.devices.values()

    def grab_both(self):
        return self.chest.grab(), self.wrist.grab()

    def start_recording(self, chest_path, wrist_path, start_epoch=None):
        self._start_writers({'chest': chest_path, 'wrist': wrist_path},
                            time.perf_counter() if start_epoch is None else start_epoch)


def dual_camera_from_config(camera_cfg: dict) -> DualCamera:
    if set(camera_cfg) != {'chest', 'wrist'}:
        raise ValueError('多视角配置请使用 cameras_from_config')
    configs = _camera_configs(camera_cfg)
    return DualCamera(configs['chest'], configs['wrist'])
