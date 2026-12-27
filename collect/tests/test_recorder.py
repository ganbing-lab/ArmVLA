"""Episode 录制测试（不需要硬件/相机）"""

import csv
import json
import os
import shutil
import threading
import time
import unittest
import uuid
from unittest.mock import patch

from collect.core.recorder import EpisodeRecorder
from collect.tests.test_mirror import FakeArm
from collect.core.mirror import MirrorController


def make_temp_dir(prefix: str) -> str:
    """在工作区根目录创建临时目录

    不用 tempfile.mkdtemp：它按 0o700 建目录，Windows 上会生成受限 DACL，
    沙箱内的进程连列目录都会被拒。
    """
    path = os.path.join(os.getcwd(), f'{prefix}{uuid.uuid4().hex[:8]}')
    os.makedirs(path)
    return path


class FakeMirror:
    """每次访问 last_sample 都产出新样本（模拟 50Hz 回读）"""

    joint_sample_source = 'encoder'

    def __init__(self):
        self.value = 0.0

    @property
    def last_sample(self):
        self.value += 0.1
        return time.perf_counter(), [self.value] * 7


class StuckMirror:
    """时间戳固定不变，用于验证重复样本不会被重复写入"""

    joint_sample_source = 'encoder'

    def __init__(self, timestamp):
        self._ts = timestamp
        self._read_once = False
        self.repeated_sample = threading.Event()

    @property
    def last_sample(self):
        if self._read_once:
            self.repeated_sample.set()
        self._read_once = True
        return self._ts, [1.0] * 7


class FakeCamera:
    def __init__(self, name, count=5):
        self.name = name
        self.frame_count = 0
        self.frame_timestamps = []
        self.started = None
        self.default_count = count
        self.stopped = False

    def start_recording(self, path, timestamps_path=None, start_epoch=None):
        self.started = (path, timestamps_path, start_epoch)
        self.frame_count = self.default_count
        self.frame_timestamps = [i / 30.0 for i in range(self.default_count)]
        with open(path, 'wb') as f:
            f.write(b'\x00')
        if timestamps_path:
            with open(timestamps_path, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['frame_index', 'timestamp'])
                for i, ts in enumerate(self.frame_timestamps):
                    w.writerow([i, f'{ts:.6f}'])

    def stop_recording(self):
        self.stopped = True


class FakeCameras:
    def __init__(self, chest_count=5, wrist_count=5):
        self.chest = FakeCamera('chest', count=chest_count)
        self.wrist = FakeCamera('wrist', count=wrist_count)

    def start_episode(self, directory, start_epoch):
        chest_path = os.path.join(directory, 'chest.mp4')
        wrist_path = os.path.join(directory, 'wrist.mp4')
        self.chest.start_recording(chest_path, chest_path.replace('.mp4', '_frames.csv'), start_epoch)
        self.wrist.start_recording(wrist_path, wrist_path.replace('.mp4', '_frames.csv'), start_epoch)

    def pause_recording(self):
        pass

    def stop_recording(self):
        self.chest.stop_recording()
        self.wrist.stop_recording()

    @property
    def frame_counts(self):
        return {'chest': self.chest.frame_count, 'wrist': self.wrist.frame_count}


class FailingCameras(FakeCameras):
    def start_episode(self, directory, start_epoch):
        raise RuntimeError('模拟相机打不开')


class TestRecording(unittest.TestCase):
    def setUp(self):
        self.tmp = make_temp_dir('_armtest_rec_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _record(self, mirror=None, cameras=None, seconds=0.15):
        mirror = mirror or FakeMirror()
        cameras = cameras or FakeCameras()
        rec = EpisodeRecorder(mirror, cameras, self.tmp, fps=30)
        rec.start(language='Pick the red cube', task='pick_place')
        time.sleep(seconds)
        rec.stop()
        return rec

    def test_episode_layout_and_naming(self):
        rec = self._record()
        name = os.path.basename(rec.last_episode_dir)
        self.assertRegex(name, r'^episode_\d{8}_001$')

        for fname in ('joints.csv', 'meta.json', 'chest.mp4', 'wrist.mp4',
                      'chest_frames.csv', 'wrist_frames.csv'):
            self.assertTrue(
                os.path.exists(os.path.join(rec.last_episode_dir, fname)), fname
            )

    def test_joints_csv_records_actual_samples_with_timestamps(self):
        rec = self._record()
        path = os.path.join(rec.last_episode_dir, 'joints.csv')
        with open(path, newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))

        self.assertEqual(rows[0], ['timestamp', 'j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'])
        self.assertGreaterEqual(len(rows) - 1, 2, '录制 0.15s 至少应有 2 个样本')

        stamps = [float(r[0]) for r in rows[1:]]
        self.assertEqual(stamps, sorted(stamps), '时间戳必须单调递增')
        self.assertEqual(len(stamps), len(set(stamps)), '时间戳不能重复')
        self.assertGreaterEqual(stamps[0], 0.0)
        self.assertTrue(all(len(r) == 8 for r in rows[1:]))

    def _record_with_stalled_joints(self, cameras):
        epoch = 1000.0
        mirror = StuckMirror(epoch)
        rec = EpisodeRecorder(mirror, cameras, self.tmp)
        with patch('collect.core.recorder.time', wraps=time) as recorder_clock:
            recorder_clock.perf_counter.return_value = epoch
            rec.start()
            self.addCleanup(rec.stop)
            self.assertTrue(mirror.repeated_sample.wait(2), '录制线程应已收到重复样本')
        return rec

    def test_duplicate_samples_are_skipped(self):
        rec = self._record_with_stalled_joints(FakeCameras(chest_count=2, wrist_count=2))
        with self.assertRaisesRegex(RuntimeError, '样本不足'):
            rec.stop()
        path = os.path.join(rec.last_episode_dir, 'joints.csv')
        with open(path, newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows) - 1, 1)

    def test_joint_stall_rejects_recording_with_120_video_frames(self):
        cameras = FakeCameras(chest_count=120, wrist_count=120)
        rec = self._record_with_stalled_joints(cameras)
        with self.assertRaisesRegex(RuntimeError, r'chest 2/120.*wrist 2/120'):
            rec.stop()
        self.assertEqual(rec.frame_count, 1)
        self.assertTrue(cameras.chest.stopped and cameras.wrist.stopped)
        self.assertFalse(os.path.exists(os.path.join(rec.last_episode_dir, 'meta.json')))
        for name in ('joints.csv', 'chest.mp4', 'wrist.mp4', 'chest_frames.csv', 'wrist_frames.csv'):
            self.assertTrue(os.path.isfile(os.path.join(rec.last_episode_dir, name)), name)

    def test_rejects_low_coverage_in_either_camera(self):
        rec = self._record_with_stalled_joints(FakeCameras(chest_count=2, wrist_count=3))
        with self.assertRaisesRegex(RuntimeError, r'wrist 2/3'):
            rec.stop()
        self.assertFalse(os.path.exists(os.path.join(rec.last_episode_dir, 'meta.json')))

    def test_meta_contents(self):
        rec = self._record()
        with open(os.path.join(rec.last_episode_dir, 'meta.json'), encoding='utf-8') as f:
            meta = json.load(f)

        self.assertEqual(meta['episode_id'], os.path.basename(rec.last_episode_dir))
        self.assertEqual(meta['language'], 'Pick the red cube')
        self.assertEqual(meta['task'], 'pick_place')
        self.assertEqual(meta['num_frames'], rec.frame_count)
        self.assertEqual(meta['joint_sample_source'], 'encoder')
        self.assertAlmostEqual(meta['duration_sec'], rec.last_row_timestamp, places=3)
        self.assertEqual(meta['frame_counts'], {'chest': 5, 'wrist': 5})
        self.assertEqual(meta['timestamp_files']['chest'], 'chest_frames.csv')
        self.assertIn('chest', meta['cameras'])

    def test_sequence_increments_within_day(self):
        rec1 = self._record()
        rec2 = self._record()
        self.assertTrue(rec1.last_episode_dir.endswith('_001'))
        self.assertTrue(rec2.last_episode_dir.endswith('_002'))

    def test_failed_start_preserves_files_without_success_marker(self):
        rec = EpisodeRecorder(FakeMirror(), FailingCameras(), self.tmp, fps=30)
        with self.assertRaises(RuntimeError):
            rec.start(language='x')
        ep = rec.last_episode_dir
        self.assertTrue(os.path.isfile(os.path.join(ep, 'joints.csv')))
        self.assertFalse(os.path.exists(os.path.join(ep, 'meta.json')))
        with open(os.path.join(ep, 'quality.json'), encoding='utf8') as source:
            report = json.load(source)
        self.assertFalse(report['valid'])
        self.assertIn('模拟相机打不开', report['reason'])

    def test_records_command_samples_when_feedback_disabled(self):
        ids = list(range(1, 8))
        controller = FakeArm(ids, {i: 0.25 for i in ids})
        executor = FakeArm(ids)
        mirror = MirrorController(executor, controller, {i: i for i in ids}, read_feedback=False)
        mirror.start()
        self.addCleanup(mirror.stop)
        rec = self._record(mirror=mirror)
        with open(os.path.join(rec.last_episode_dir, 'joints.csv'), newline='', encoding='utf-8') as f:
            _, *rows = csv.reader(f)
        self.assertTrue(rows)
        self.assertTrue(all(row[1:] == ['0.250000'] * 7 for row in rows))
        with open(os.path.join(rec.last_episode_dir, 'meta.json'), encoding='utf-8') as f:
            meta = json.load(f)
            self.assertEqual(meta['joint_sample_source'], 'command')
            self.assertIsNone(meta['telemetry_file'])
        self.assertFalse(os.path.exists(os.path.join(rec.last_episode_dir, 'telemetry.csv')))

    def test_missing_joint_samples_leave_episode_unpublished(self):
        ids = list(range(1, 8))
        mirror = MirrorController(FakeArm(ids), FakeArm(ids), {i: i for i in ids})
        cameras = FakeCameras()
        rec = EpisodeRecorder(mirror, cameras, self.tmp)
        rec.start()
        with self.assertRaises(RuntimeError):
            rec.stop()
        self.assertTrue(cameras.wrist.stopped)
        self.assertFalse(os.path.exists(os.path.join(rec.last_episode_dir, 'meta.json')))

    def test_stop_without_start_is_noop(self):
        rec = EpisodeRecorder(FakeMirror(), FakeCameras(), self.tmp, fps=30)
        rec.stop()  # 不应抛异常
        self.assertFalse(rec.is_recording)


if __name__ == '__main__':
    unittest.main()
