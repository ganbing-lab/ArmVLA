"""
Episode 录制器
协调 MirrorController + CameraGroup：
- 按完整控制周期从 mirror 队列取执行臂编码器角度（调试模式为指令目标）及其采样时间戳
- 视频由相机线程写 mp4，同时写 *_frames.csv 逐帧时间戳
- episode 命名：episode_YYYYMMDD_NNN（当天递增序号，与文档一致）
- meta.json 记录帧数、sidecar 文件名，便于转换脚本按时间戳对齐

时间基准：time.perf_counter()，所有相对时间戳都减去 episode 起始时刻。
"""

import csv
from contextlib import ExitStack
import math
from queue import Empty
from ..services.diagnostics import provenance, save_json
from ..services.session import JointTelemetry
from ..services.validation import inspect_streams
import os
import threading
import time
from datetime import datetime
from typing import Optional

from ..timestamps import (joint_names, load_commands, load_frame_timestamps,
                          load_joint_table, training_indices)
from .mirror import MirrorController
from .camera import CameraGroup



class EpisodeRecorder:
    """
    使用方式：
        recorder = EpisodeRecorder(mirror, cameras, output_dir, fps=30)
        recorder.start(language='Pick the red cube and place it on the right')
        # ... 操控臂示教 ...
        recorder.stop()
        path = recorder.last_episode_dir
    """

    def __init__(
        self,
        mirror: MirrorController,
        cameras: CameraGroup,
        output_dir: str,
        fps: int = 30,
        operator: str = 'operator',
        config=None,
    ):
        self.config = config or {}
        policy = self.config.get('recording', {})
        for key in ('max_step_rad', 'max_gap_sec', 'min_fps_ratio', 'min_overlap_ratio'):
            value = policy.get(key, 1)
            if not math.isfinite(value) or value <= 0 or (key.endswith('ratio') and value > 1):
                raise ValueError(f'无效的质量阈值 {key}')
        self.names = joint_names(self.config)
        self.channel = getattr(mirror, 'samples', None)
        self.mirror     = mirror
        self.cameras    = cameras
        self.output_dir = output_dir
        self.fps        = fps
        self.operator   = operator
        self.interval   = 1.0 / fps

        self._failure_lock = threading.Lock()
        self.invalid_reason = None
        self._report = {}
        self._pending = False
        self._video_frozen = False
        self._recording   = False
        self._thread: Optional[threading.Thread] = None
        self._episode_dir: Optional[str] = None
        self._start_time: float = 0.0
        self._language: str = ''
        self._task: str = ''
        self._frame_count: int = 0
        self._last_sample_ts: Optional[float] = None
        self._last_row_ts: float = 0.0
        self._sample_error: Optional[Exception] = None

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def last_episode_dir(self) -> Optional[str]:
        return self._episode_dir

    @property
    def elapsed(self) -> float:
        """当前录制时长（秒），未录制时返回 0"""
        if not self._recording:
            return 0.0
        return time.perf_counter() - self._start_time

    @property
    def frame_count(self) -> int:
        """已写入 joints.csv 的样本数"""
        return self._frame_count

    @property
    def last_row_timestamp(self) -> float:
        """最后一个关节样本的相对时间戳（秒）"""
        return self._last_row_ts

    # ------------------------------------------------------------------
    # episode 命名
    # ------------------------------------------------------------------

    def _next_episode_id(self) -> str:
        """当天序号递增：episode_YYYYMMDD_001"""
        prefix = f'episode_{datetime.now().strftime("%Y%m%d")}_'
        os.makedirs(self.output_dir, exist_ok=True)

        max_n = 0
        for name in os.listdir(self.output_dir):
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix):]
            if suffix.isdigit():
                max_n = max(max_n, int(suffix))

        n = max_n + 1
        while os.path.exists(os.path.join(self.output_dir, f'{prefix}{n:03d}')):
            n += 1
        return f'{prefix}{n:03d}'

    # ------------------------------------------------------------------
    # 录制控制
    # ------------------------------------------------------------------

    def start(self, language: str = '', task: str = 'pick_place'):
        """开始录制一个 episode"""
        if self._recording or self.pending_shutdown:
            raise RuntimeError('已在录制中，请先 stop()')

        ep_id = self._next_episode_id()
        ep_dir = os.path.join(self.output_dir, ep_id)
        os.makedirs(ep_dir, exist_ok=False)

        if self._episode_dir is not None:
            self.invalid_reason = None  # A reused recorder starts a new episode.
        self._episode_dir = ep_dir
        self._video_frozen = False
        self._language    = language
        self._task        = task
        self._frame_count = 0
        self._last_sample_ts = None
        self._last_row_ts = 0.0
        self._sample_error = None
        self._report = {}
        self._motion = self._telemetry = None
        self._tables = ExitStack()
        self._queue = None

        self._csv_file = None
        opening_video = False
        try:
            # 先创建关节 CSV，所有相机使用同一个起始时刻。
            self._csv_file, self._csv_writer = self._open_table('joints.csv', ['timestamp', *self.names])
            self.version = provenance(ep_dir, self.config)
            if self.channel:
                self._motion, self._motion_writer = self._open_table('motion.csv', [
                    'timestamp', 'command_timestamp', *['command_' + n for n in self.names],
                    'controller_timestamp', *[f'controller_{i}' for i in self.mirror.controller_arm.ids]])
                if self.mirror.read_feedback:
                    self._telemetry_header = ['timestamp', *(
                        f'{name}_{field}' for name in self.names for field in JointTelemetry._fields
                    )]
                    self._telemetry, self._telemetry_writer = self._open_table(
                        'telemetry.csv', self._telemetry_header)
                self._queue = self.channel.attach()
            self._start_time = time.perf_counter()
            self._csv_file.flush()
            # 开始视频录制（同时写 *_frames.csv 时间戳）
            opening_video = True
            self.cameras.start_episode(ep_dir, self._start_time)
        except Exception as exc:
            if self._queue is not None:
                self.channel.detach()
            self.invalidate(f'启动录制失败: {exc}')
            self._pending = opening_video and getattr(self.cameras, 'pending_writes', False) is True
            try:
                self._close_tables()
            except Exception as cleanup:
                exc.add_note(f'关闭采样文件失败: {cleanup}')
            self._save_failure(exc)
            raise

        # 启动录制线程
        self._recording = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name='recorder'
        )
        try:
            self._thread.start()
        except Exception as exc:
            self._thread = None
            self.invalidate(f'写盘线程启动失败: {exc}')
            self.stop()
            raise

    def invalidate(self, reason):
        # Tk may detect a control fault while the startup job is opening video.
        with self._failure_lock:
            if not self.invalid_reason:
                self.invalid_reason = reason

    def _save_failure(self, exc):
        # Preserve the first cause across cleanup failures and stop retries.
        self.invalidate(str(exc) or type(exc).__name__)
        secondary = self._report.setdefault('secondary_errors', [])
        for detail in (str(exc), *getattr(exc, '__notes__', [])):
            if detail and detail not in self.invalid_reason and detail not in secondary:
                secondary.append(detail)
        if self.invalid_reason != str(exc):
            exc.add_note(f'首发故障: {self.invalid_reason}')
        try:
            save_json(self._episode_dir, 'quality.json',
                      {**self._report, 'valid': False, 'reason': self.invalid_reason})
        except Exception as report_error:
            detail = f'写入质量报告失败: {report_error}'
            secondary.append(detail)
            exc.add_note(detail)

    def _open_table(self, filename, header):
        path = os.path.join(self._episode_dir, filename)
        table = self._tables.enter_context(open(path, 'w', newline='', encoding='utf-8'))
        writer = csv.writer(table)
        writer.writerow(header)
        return table, writer

    def _close_tables(self):
        self._tables.close()

    def freeze(self):
        """Stop accepting samples; finalization can run on another thread."""
        if self._recording:
            if self.channel:
                self.channel.detach()
            self._duration = self.elapsed
            self._pending = True
            self._recording = False
        if self.pending_shutdown and not self._video_frozen:
            self.cameras.pause_recording()
            self._video_frozen = True

    def stop(self):
        if not self._recording and not self.pending_shutdown:
            return
        try:
            self.freeze()
            self._finish()
        except Exception as exc:
            self._save_failure(exc)
            raise

    @property
    def pending_shutdown(self):
        return self._pending or (self._thread is not None and not self._recording)

    @property
    def recording_error(self):
        if self._sample_error:
            return f'关节数据写入失败: {self._sample_error}'
        return self.cameras.recording_error

    def _finish(self):
        if self._thread:
            self._thread.join(timeout=3.0)
            if self._thread.is_alive():
                self.invalidate('写盘线程停止超时')
                self.cameras.stop_recording()
                raise TimeoutError(self.invalid_reason)
            self._thread = None
        if self._sample_error:
            self.invalidate(f'关节数据写入失败: {self._sample_error}')
        try:
            self.cameras.stop_recording()
        except Exception as exc:
            try:
                self._close_tables()
            except Exception as cleanup:
                exc.add_note(f'关闭采样文件失败: {cleanup}')
            raise
        else:
            self._close_tables()
        finally:
            self._pending = getattr(self.cameras, 'pending_writes', False) is True
        if self._sample_error:
            raise RuntimeError(f'关节数据写入失败: {self._sample_error}') from self._sample_error
        if self.invalid_reason or getattr(self.mirror, 'fault', None):
            raise RuntimeError(self.invalid_reason or str(self.mirror.fault))
        if not self._frame_count:
            raise RuntimeError('未录到关节样本，本次录制无效')
        frame_counts = self.cameras.frame_counts
        if not frame_counts or set(frame_counts) != set(self.config.get('cameras', frame_counts)):
            raise RuntimeError('录制相机与配置快照不一致')
        timestamp_files = {name: f'{name}_frames.csv' for name in frame_counts}
        self._validate_joint_coverage(frame_counts, timestamp_files)
        save_json(self._episode_dir, 'quality.json', {**self._report, 'valid': True})
        meta = {
            **self.version,
            'schema_version': 2 if self.channel else 1,
            'motion_file': 'motion.csv' if self.channel else None,
            'telemetry_file': 'telemetry.csv' if self._telemetry is not None else None,
            'training_candidate': bool(self.config and self._report.get('training_rows')),
            'episode_id': os.path.basename(self._episode_dir),
            'task':       self._task,
            'language':   self._language,
            'date':       datetime.now().strftime('%Y-%m-%d'),
            'operator':   self.operator,
            'duration_sec': round(self._last_row_ts, 3),
            'joint_sample_source': self.mirror.joint_sample_source,
            'num_frames': self._frame_count,
            'fps':        self.fps,
            'cameras':    list(timestamp_files),
            'frame_counts': frame_counts,
            'timestamp_files': timestamp_files,
            'notes':      '',
        }
        save_json(self._episode_dir, 'meta.json', meta)

    def _validate_telemetry(self, joint_ts):
        with open(self._telemetry.name, encoding='utf-8', newline='') as source:
            reader = csv.reader(source)
            if next(reader, None) != self._telemetry_header:
                raise ValueError('遥测表头错误')
            for ts in joint_ts:
                row = next(reader, [])
                if (len(row) != len(self._telemetry_header) or float(row[0]) != ts
                        or not all(math.isfinite(float(v)) for v in row[1:])):
                    raise ValueError(f'第 {reader.line_num} 行遥测数据缺失、非有限或与关节时间戳不一致')
            if next(reader, None) is not None:
                raise ValueError('遥测样本多于关节样本')

    def _validate_joint_coverage(self, frame_counts, timestamp_files):
        joint_ts, _ = load_joint_table(self._episode_dir)
        if len(joint_ts) != self._frame_count:
            raise RuntimeError('关节样本数与写入记录不一致')
        if self.channel:
            commands, _ = load_commands(self._episode_dir, joint_ts)
        if self._telemetry is not None:
            self._validate_telemetry(joint_ts)
        streams = {}
        for camera, filename in timestamp_files.items():
            times = load_frame_timestamps(os.path.join(self._episode_dir, filename), strict=True)
            if len(times) != frame_counts[camera]:
                raise RuntimeError(f'{camera} 时间戳与视频帧数不一致')
            streams[camera] = times
        self._report = inspect_streams(joint_ts, streams, getattr(self, '_duration', joint_ts[-1]),
                                       self.fps, self.config.get('recording', {}),
                                       self.config.get('cameras', {}))
        if self.channel and self.mirror.read_feedback:
            self._report['training_rows'] = sum(
                1 for _ in training_indices(joint_ts, commands, streams, self.fps))
        if self._report['errors']:
            raise RuntimeError('录制无效：' + '，'.join(self._report['errors']))

    def _loop(self):
        try:
            if self._queue is None:
                self._poll_legacy()
                return
            while self._recording or not self._queue.empty():
                try:
                    cycle = self._queue.get(timeout=0.02)
                except Empty:
                    continue
                if cycle.controller_time < self._start_time:
                    continue
                if (len(cycle.command) != len(self.names)
                        or len(cycle.controller) != len(self.mirror.controller_arm.ids)
                        or not all(map(math.isfinite, (*cycle.command, *cycle.controller)))
                        or not cycle.controller_time <= cycle.command_time <= cycle.timestamp):
                    raise ValueError('不完整的控制周期')
                rel = cycle.timestamp - self._start_time
                if self._telemetry is not None:
                    if (not cycle.telemetry or len(cycle.telemetry) != len(self.names)
                            or any(not isinstance(j, JointTelemetry) or not all(map(math.isfinite, j))
                                   for j in cycle.telemetry)):
                        raise ValueError('执行臂遥测缺失或无效')
                    self._telemetry_writer.writerow([rel, *(v for j in cycle.telemetry for v in j)])
                self._motion_writer.writerow([rel, cycle.command_time - self._start_time,
                                              *cycle.command, cycle.controller_time - self._start_time,
                                              *cycle.controller])
                self._csv_writer.writerow([rel, *[f'{v:.6f}' for v in cycle.position]])
                self._frame_count += 1
                self._last_row_ts = rel
                if self._frame_count % 50 == 0:
                    self._csv_file.flush()
                    self._motion.flush()
                    if self._telemetry is not None:
                        self._telemetry.flush()
        except Exception as exc:
            self._sample_error = exc

    def _poll_legacy(self):
        while self._recording:
            t0 = time.perf_counter()

            sample = self.mirror.last_sample
            if sample is not None:
                sample_ts, angles = sample
                if sample_ts != self._last_sample_ts:
                    rel = sample_ts - self._start_time
                    if rel >= 0.0:
                        try:
                            self._csv_writer.writerow([f'{rel:.4f}'] + [f'{v:.6f}' for v in angles])
                            if (self._frame_count + 1) % 30 == 0:
                                self._csv_file.flush()
                        except (OSError, csv.Error) as error:
                            self._sample_error = error
                            return
                        self._frame_count += 1
                        self._last_row_ts = rel
                    self._last_sample_ts = sample_ts

            elapsed = time.perf_counter() - t0
            sleep_t = self.interval - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)
