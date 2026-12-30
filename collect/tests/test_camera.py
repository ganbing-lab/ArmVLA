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
from unittest.mock import Mock, patch

import cv2

import numpy as np

from collect.core.camera import (
    Camera, CameraConfig, DualCamera, Frame, cameras_from_config, dual_camera_from_config, timestamps_path_for,
)


def make_temp_dir(prefix: str) -> str:
    path = os.path.join(os.getcwd(), f'{prefix}{uuid.uuid4().hex[:8]}')
    os.makedirs(path)
    return path


class TestCameraGroup(unittest.TestCase):
    def setUp(self):
        self.cfg = {name: dict(device_id=i, width=64, height=48, fps=30)
                    for i, name in enumerate(('top', 'left', 'tool'))}

    def test_invalid_names_and_devices_fail_before_open(self):
        spec = self.cfg['top']
        for settings in ({}, {'joints': spec}, {'../bad': spec}, {'COM1': spec},
                         {'Top': spec, 'top': self.cfg['tool']},
                         {'a': spec, 'b': spec}, {'top': dict(spec, width=63)},
                         {'top': dict(spec, device_id=-1)}, {'top': dict(spec, fps=0)}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                cameras_from_config(settings)

    def test_start_failure_releases_every_device(self):
        group = cameras_from_config(self.cfg)
        for camera in group.devices.values():
            camera.start = Mock()
            camera.stop = Mock()
        group.devices['tool'].start.side_effect = RuntimeError('device busy')
        with self.assertRaisesRegex(RuntimeError, 'busy'):
            group.start()
        for camera in group.devices.values():
            camera.stop.assert_called_once()

    def test_last_writer_failure_rolls_back_all_views(self):
        root = make_temp_dir('_group_')
        self.addCleanup(shutil.rmtree, root)
        group = cameras_from_config(self.cfg)
        writers = [Mock(), Mock(), Mock()]
        writers[-1].isOpened.return_value = False
        with patch('collect.core.camera.cv2.VideoWriter', side_effect=writers):
            with self.assertRaisesRegex(RuntimeError, 'tool'):
                group.start_episode(root, 12.5)
        self.assertFalse(group.pending_writes)
        for writer in writers:
            writer.release.assert_called_once()

    def test_stale_or_failed_extra_view_is_not_ignored(self):
        group = cameras_from_config(self.cfg)
        for camera in group.devices.values():
            camera._latest = Frame(np.zeros((48, 64, 3), np.uint8), 100)
        with patch('collect.core.camera.time.perf_counter', return_value=100.05):
            self.assertTrue(group.is_ready)
            group.devices['tool']._latest.timestamp = 99
            self.assertFalse(group.is_ready)
            group.devices['tool']._latest = Frame(np.zeros((12, 16, 3), np.uint8), 100)
            self.assertIn('tool 图像格式', group.readiness_error)
        group.devices['tool']._recording_error = IOError('disk')
        self.assertIn('tool', group.recording_error)


class TestCameraRotation(unittest.TestCase):
    def setUp(self):
        self.cfg = {name: dict(device_id=i, width=4, height=2, fps=30)
                    for i, name in enumerate(('chest', 'wrist'))}

    def test_independent_rotation_for_preview_and_recording(self):
        self.cfg['chest']['rotate_180'] = True
        self.cfg['wrist']['rotate_180'] = False
        cameras = dual_camera_from_config(self.cfg)
        image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        for cam, expected in ((cameras.chest, image[::-1, ::-1]), (cameras.wrist, image)):
            def read_once(cam=cam):
                cam._running = False
                return True, image.copy()

            cam._cap = Mock()
            cam._cap.read.side_effect = read_once
            cam._running = cam._recording = True
            cam._writer = Mock()
            with patch.object(cam, '_record_frame_timestamp') as timestamp:
                cam._loop()
            np.testing.assert_array_equal(cam.grab().image, expected)
            np.testing.assert_array_equal(cam._writer.write.call_args.args[0], expected)
            timestamp.assert_called_once_with(cam.grab().timestamp)

    def test_missing_flag_defaults_to_off_and_strings_are_rejected(self):
        cameras = dual_camera_from_config(self.cfg)
        self.assertFalse(cameras.chest.cfg.rotate_180)
        self.assertFalse(cameras.wrist.cfg.rotate_180)
        self.cfg['wrist']['rotate_180'] = 'false'
        with self.assertRaisesRegex(ValueError, 'wrist.rotate_180'):
            dual_camera_from_config(self.cfg)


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
            with cam._write_lock:
                for ts, shape in (
                    (start_epoch - 0.01, (48, 64, 3)),
                    (start_epoch, (48, 64, 3)),
                    (start_epoch + 0.02, (24, 32, 3)),
                    (start_epoch + 0.033, (48, 64, 3)),
                    (start_epoch + 0.066, (48, 64, 3)),
                ):
                    cam._write_frame(Frame(np.zeros(shape, dtype=np.uint8), ts))
        finally:
            cam.stop_recording()

        self.assertEqual(cam.frame_count, 3)
        self.assertEqual([round(t, 3) for t in cam.frame_timestamps], [0.0, 0.033, 0.066])
        capture = cv2.VideoCapture(video)
        try:
            decoded_count = 0
            while capture.read()[0]:
                decoded_count += 1
            self.assertEqual(decoded_count, cam.frame_count)
        finally:
            capture.release()

        with open(sidecar, newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ['frame_index', 'timestamp'])
        self.assertEqual([int(r[0]) for r in rows[1:]], [0, 1, 2])
        self.assertEqual([round(float(r[1]), 3) for r in rows[1:]], [0.0, 0.033, 0.066])

    def test_wrist_sidecar_failure_releases_both_writers(self):
        cameras = DualCamera(self.cfg, self.cfg)
        chest = os.path.join(self.tmp, 'chest.mp4')
        wrist = os.path.join(self.tmp, 'wrist.mp4')
        os.mkdir(timestamps_path_for(wrist))
        writers = [Mock(), Mock()]
        with patch('collect.core.camera.cv2.VideoWriter', side_effect=writers):
            with self.assertRaises(OSError):
                cameras.start_recording(chest, wrist)
        for cam, writer in zip((cameras.chest, cameras.wrist), writers):
            writer.release.assert_called_once()
            self.assertFalse(cam._recording)
            self.assertIsNone(cam._writer)
            self.assertIsNone(cam._ts_file)

    def test_silent_video_write_failure_fails_validation(self):
        cam = Camera(self.cfg)
        writer = Mock()
        capture = Mock()
        capture.get.return_value = 1  # Even a plausible container count is not enough.
        capture.read.return_value = (False, None)
        with patch('collect.core.camera.cv2.VideoWriter', return_value=writer):
            cam.start_recording('missing-frame.mp4', start_epoch=1000.0)
            with cam._write_lock:
                cam._write_frame(Frame(np.zeros((48, 64, 3), dtype=np.uint8), 1000.0))
        with patch('collect.core.camera.cv2.VideoCapture', return_value=capture):
            with self.assertRaises(RuntimeError):
                cam.stop_recording()
        writer.release.assert_called_once()
        capture.release.assert_called_once()

    def test_both_cameras_close_before_any_validation(self):
        cameras = DualCamera(self.cfg, self.cfg)
        writers = [Mock(), Mock()]
        closed = []

        def release_chest():
            self.assertFalse(cameras.wrist._recording)
            closed.append('chest')

        def validate_chest():
            self.assertEqual(closed, ['chest', 'wrist'])
            raise RuntimeError('chest validation failed')

        writers[0].release.side_effect = release_chest
        writers[1].release.side_effect = lambda: closed.append('wrist')
        with patch('collect.core.camera.cv2.VideoWriter', side_effect=writers):
            cameras.start_recording(os.path.join(self.tmp, 'chest.mp4'), os.path.join(self.tmp, 'wrist.mp4'))
        with (patch.object(cameras.chest, '_validate_video', side_effect=validate_chest),
              patch.object(cameras.wrist, '_validate_video') as validate_wrist):
            with self.assertRaisesRegex(RuntimeError, 'chest validation failed'):
                cameras.stop_recording()
        validate_wrist.assert_called_once()

    def test_stuck_write_does_not_block_freeze_or_lose_handle(self):
        cameras = DualCamera(self.cfg, self.cfg)
        cam = cameras.chest
        cam.WRITE_WAIT = 0.01
        cam._recording = cameras.wrist._recording = True
        writer = cam._writer = Mock()
        with cam._write_lock:
            cameras.pause_recording()
            self.assertFalse(cam._recording or cameras.wrist._recording)
            with self.assertRaises(TimeoutError):
                cameras.stop_recording()
            writer.release.assert_not_called()
            self.assertTrue(cameras.pending_writes)
        cam.stop_recording(validate=False)
        writer.release.assert_called_once()
        self.assertFalse(cameras.pending_writes)

    def test_camera_error_is_visible_before_stop(self):
        cameras = DualCamera(self.cfg, self.cfg)
        cam = cameras.wrist
        cam._writer = Mock()
        cam._writer.write.side_effect = OSError('disk full')
        cam._recording = True
        cam._write_frame(Frame(np.zeros((48, 64, 3), dtype=np.uint8), 1.0))
        self.assertIn('disk full', cameras.recording_error)
        with self.assertRaisesRegex(RuntimeError, 'disk full'):
            cam.stop_recording()

    def test_stop_recording_without_start_is_noop(self):
        cam = Camera(self.cfg)
        cam.stop_recording()
        self.assertEqual(cam.frame_count, 0)


if __name__ == '__main__':
    unittest.main()
