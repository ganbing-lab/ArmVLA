"""Episode 录制测试（不需要硬件/相机）"""

import csv
import json
import os
import shutil
import time
import unittest
import uuid

from collect.core.recorder import EpisodeRecorder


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

    def __init__(self):
        self.value = 0.0

    @property
    def last_sample(self):
        self.value += 0.1
        return time.monotonic(), [self.value] * 7


class StuckMirror:
    """时间戳固定不变，用于验证重复样本不会被重复写入"""

    def __init__(self):
        self._ts = None

    @property
    def last_sample(self):
        if self._ts is None:
            self._ts = time.monotonic()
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
    def __init__(self):
        self.chest = FakeCamera('chest')
        self.wrist = FakeCamera('wrist')

    def start_recording(self, chest_path, wrist_path, start_epoch=None):
        self.chest.start_recording(chest_path, chest_path.replace('.mp4', '_frames.csv'), start_epoch)
        self.wrist.start_recording(wrist_path, wrist_path.replace('.mp4', '_frames.csv'), start_epoch)

    def stop_recording(self):
        self.chest.stop_recording()
        self.wrist.stop_recording()

    @property
    def frame_counts(self):
        return {'chest': self.chest.frame_count, 'wrist': self.wrist.frame_count}


class FailingCameras(FakeCameras):
    def start_recording(self, chest_path, wrist_path, start_epoch=None):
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

    def test_duplicate_samples_are_skipped(self):
        rec = self._record(mirror=StuckMirror(), seconds=0.12)
        path = os.path.join(rec.last_episode_dir, 'joints.csv')
        with open(path, newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows) - 1, 1)

    def test_meta_contents(self):
        rec = self._record()
        with open(os.path.join(rec.last_episode_dir, 'meta.json'), encoding='utf-8') as f:
            meta = json.load(f)

        self.assertEqual(meta['episode_id'], os.path.basename(rec.last_episode_dir))
        self.assertEqual(meta['language'], 'Pick the red cube')
        self.assertEqual(meta['task'], 'pick_place')
        self.assertEqual(meta['num_frames'], rec.frame_count)
        self.assertAlmostEqual(meta['duration_sec'], rec.last_row_timestamp, places=3)
        self.assertEqual(meta['frame_counts'], {'chest': 5, 'wrist': 5})
        self.assertEqual(meta['timestamp_files']['chest'], 'chest_frames.csv')
        self.assertIn('chest', meta['cameras'])

    def test_sequence_increments_within_day(self):
        rec1 = self._record()
        rec2 = self._record()
        self.assertTrue(rec1.last_episode_dir.endswith('_001'))
        self.assertTrue(rec2.last_episode_dir.endswith('_002'))

    def test_failed_start_leaves_no_partial_episode(self):
        rec = EpisodeRecorder(FakeMirror(), FailingCameras(), self.tmp, fps=30)
        with self.assertRaises(RuntimeError):
            rec.start(language='x')
        self.assertEqual(os.listdir(self.tmp), [])

    def test_stop_without_start_is_noop(self):
        rec = EpisodeRecorder(FakeMirror(), FakeCameras(), self.tmp, fps=30)
        rec.stop()  # 不应抛异常
        self.assertFalse(rec.is_recording)


if __name__ == '__main__':
    unittest.main()
