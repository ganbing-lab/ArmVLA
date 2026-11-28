"""
Episode 录制器
协调 MirrorController + DualCamera，以 30Hz 写 joints.csv + meta.json，
视频由相机线程直接写入 mp4。
"""

import csv
import json
import os
import threading
import time
from datetime import datetime
from typing import Optional

from .mirror import MirrorController
from .camera import DualCamera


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
        self._frame_count: int = 0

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
        return time.time() - self._start_time

    def start(self, language: str = '', task: str = 'pick_place'):
        """开始录制一个 episode"""
        if self._recording:
            raise RuntimeError('已在录制中，请先 stop()')

        # 创建 episode 目录
        ep_id = datetime.now().strftime('episode_%Y%m%d_%H%M%S')
        ep_dir = os.path.join(self.output_dir, ep_id)
        os.makedirs(ep_dir, exist_ok=True)

        self._episode_dir = ep_dir
        self._language    = language
        self._task        = task
        self._frame_count = 0
        self._start_time  = time.time()

        # 开始视频录制
        self.cameras.start_recording(
            chest_path=os.path.join(ep_dir, 'chest.mp4'),
            wrist_path=os.path.join(ep_dir, 'wrist.mp4'),
        )

        # 打开 CSV
        self._csv_path = os.path.join(ep_dir, 'joints.csv')
        self._csv_file = open(self._csv_path, 'w', newline='', encoding='utf-8')
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(
            ['timestamp', 'j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper']
        )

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

        # 停止视频
        self.cameras.stop_recording()

        # 关闭 CSV
        self._csv_file.close()

        # 写 meta.json
        duration = time.time() - self._start_time
        meta = {
            'episode_id': os.path.basename(self._episode_dir),
            'task':       self._task,
            'language':   self._language,
            'date':       datetime.now().strftime('%Y-%m-%d'),
            'operator':   self.operator,
            'duration_sec': round(duration, 3),
            'num_frames': self._frame_count,
            'fps':        self.fps,
            'cameras':    ['chest', 'wrist'],
            'notes':      '',
        }
        with open(os.path.join(self._episode_dir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # 录制循环（30Hz）
    # ------------------------------------------------------------------

    def _loop(self):
        while self._recording:
            t0 = time.monotonic()
            ts = time.time() - self._start_time

            angles = self.mirror.last_executor_rad
            if angles is not None:
                row = [f'{ts:.4f}'] + [f'{v:.6f}' for v in angles]
                self._csv_writer.writerow(row)
                self._frame_count += 1

            elapsed = time.monotonic() - t0
            sleep_t = self.interval - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)
