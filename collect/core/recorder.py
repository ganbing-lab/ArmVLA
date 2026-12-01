"""
Episode 录制器
协调 MirrorController + DualCamera：
- 约 30Hz 从 mirror 取执行臂编码器角度（调试模式为指令目标）及其采样时间戳
- 视频由相机线程写 mp4，同时写 *_frames.csv 逐帧时间戳
- episode 命名：episode_YYYYMMDD_NNN（当天递增序号，与文档一致）
- meta.json 记录帧数、sidecar 文件名，便于转换脚本按时间戳对齐

时间基准：time.monotonic()，所有相对时间戳都减去 episode 起始时刻。
"""

import csv
import json
import os
import threading
import time
from datetime import datetime
from typing import Optional

from ..timestamps import coverage, load_frame_timestamps, load_joint_table
from .mirror import MirrorController
from .camera import DualCamera


MIN_FRAME_COVERAGE = 0.95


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
        cameras: DualCamera,
        output_dir: str,
        fps: int = 30,
        operator: str = 'operator',
    ):
        self.mirror     = mirror
        self.cameras    = cameras
        self.output_dir = output_dir
        self.fps        = fps
        self.operator   = operator
        self.interval   = 1.0 / fps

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
        return time.monotonic() - self._start_time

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
        if self._recording:
            raise RuntimeError('已在录制中，请先 stop()')

        ep_id = self._next_episode_id()
        ep_dir = os.path.join(self.output_dir, ep_id)
        os.makedirs(ep_dir, exist_ok=False)

        self._episode_dir = ep_dir
        self._language    = language
        self._task        = task
        self._frame_count = 0
        self._last_sample_ts = None
        self._last_row_ts = 0.0
        self._sample_error = None
        self._start_time  = time.monotonic()

        self._csv_file = None
        try:
            # 先创建关节 CSV，两路相机使用同一个起始时刻。
            self._csv_file = open(os.path.join(ep_dir, 'joints.csv'), 'w', newline='', encoding='utf-8')
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(['timestamp', 'j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'])
            self._csv_file.flush()
            # 开始视频录制（同时写 *_frames.csv 时间戳）
            self.cameras.start_recording(
                chest_path=os.path.join(ep_dir, 'chest.mp4'),
                wrist_path=os.path.join(ep_dir, 'wrist.mp4'),
                start_epoch=self._start_time,
            )
        except Exception:
            if self._csv_file is not None:
                try:
                    self._csv_file.close()
                except OSError:
                    pass
            self._episode_dir = None
            # 清理半成品，避免留下无效 episode
            for name in ('joints.csv', 'chest.mp4', 'wrist.mp4',
                         'chest_frames.csv', 'wrist_frames.csv'):
                p = os.path.join(ep_dir, name)
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            try:
                os.rmdir(ep_dir)
            except OSError:
                pass
            raise

        # 启动录制线程
        self._recording = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name='recorder'
        )
        self._thread.start()

    def stop(self):
        """停止录制，写入 meta.json"""
        if not self._recording:
            return

        self._recording = False
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None

        try:
            self.cameras.stop_recording()
        finally:
            self._csv_file.close()

        if self._sample_error is not None:
            raise RuntimeError('关节数据写入失败，本次录制无效') from self._sample_error
        if not self._frame_count:
            raise RuntimeError('未录到关节样本，本次录制无效')

        frame_counts = self.cameras.frame_counts
        timestamp_files = {'chest': 'chest_frames.csv', 'wrist': 'wrist_frames.csv'}
        self._validate_joint_coverage(frame_counts, timestamp_files)

        meta = {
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
        with open(os.path.join(self._episode_dir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def _validate_joint_coverage(self, frame_counts: dict[str, int], timestamp_files: dict[str, str]):
        # 按实际落盘的精度检查，使用与后续转换相同的最近邻算法。
        joint_ts, _ = load_joint_table(self._episode_dir)
        tolerance = 1.5 / self.fps
        failures = []
        for camera, filename in timestamp_files.items():
            frame_ts = load_frame_timestamps(os.path.join(self._episode_dir, filename))
            if len(frame_ts) != frame_counts[camera]:
                raise RuntimeError(f'{camera} 的时间戳行数与视频帧数不一致，本次录制无效')
            matched, total, ratio = coverage(frame_ts, joint_ts, tolerance=tolerance)
            if ratio < MIN_FRAME_COVERAGE:
                failures.append(f'{camera} {matched}/{total} 帧（{ratio:.1%}）')
        if failures:
            details = '，'.join(failures)
            raise RuntimeError(f'关节样本覆盖率低于 {MIN_FRAME_COVERAGE:.0%}：{details}。原始文件已保留。')

    # ------------------------------------------------------------------
    # 录制循环（约 30Hz）
    # ------------------------------------------------------------------

    def _loop(self):
        while self._recording:
            t0 = time.monotonic()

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

            elapsed = time.monotonic() - t0
            sleep_t = self.interval - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)
