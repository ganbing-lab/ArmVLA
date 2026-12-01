"""相机录制 sidecar 时间戳测试（不需要真实相机）

用 cv2.VideoWriter 写几帧合成图像，检查：
- 帧序号与时间戳一一对应
- 时间戳以 episode 起始为零点
- stop_recording 后文件完整、帧数正确
"""

import csv
import os
import shutil
import unittest
import uuid

import numpy as np

from collect.core.camera import Camera, CameraConfig, timestamps_path_for


def make_temp_dir(prefix: str) -> str:
    path = os.path.join(os.getcwd(), f'{prefix}{uuid.uuid4().hex[:8]}')
    os.makedirs(path)
    return path


class TestCameraTimestamps(unittest.TestCase):
    def setUp(self):
        self.tmp = make_temp_dir('_armtest_cam_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = CameraConfig(name='test', device_id=0, width=64, height=48, fps=30)

    def test_sidecar_timestamps_and_frame_count(self):
        video = os.path.join(self.tmp, 'chest.mp4')
        sidecar = timestamps_path_for(video)
        self.assertTrue(sidecar.endswith('chest_frames.csv'))

        cam = Camera(self.cfg)
        start_epoch = 1000.0
        cam.start_recording(video, sidecar, start_epoch=start_epoch)
        try:
            with cam._lock:
                for ts in (start_epoch, start_epoch + 0.033, start_epoch + 0.066):
                    cam._writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
                    cam._record_frame_timestamp(ts)
        finally:
            cam.stop_recording()

        self.assertEqual(cam.frame_count, 3)
        self.assertEqual([round(t, 3) for t in cam.frame_timestamps], [0.0, 0.033, 0.066])
        self.assertTrue(os.path.getsize(video) > 0)

        with open(sidecar, newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ['frame_index', 'timestamp'])
        self.assertEqual([int(r[0]) for r in rows[1:]], [0, 1, 2])
        self.assertEqual([round(float(r[1]), 3) for r in rows[1:]], [0.0, 0.033, 0.066])

    def test_stop_recording_without_start_is_noop(self):
        cam = Camera(self.cfg)
        cam.stop_recording()
        self.assertEqual(cam.frame_count, 0)


if __name__ == '__main__':
    unittest.main()
