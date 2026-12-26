"""无需 USB 相机，覆盖驱动枚举、实测和多路选档。"""
import itertools
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from collect.core import camera_modes as modes
from collect.core.camera import cameras_from_config, dual_camera_from_config


class TestModes(unittest.TestCase):
    def setUp(self):
        self.pair = dual_camera_from_config({
            'chest': dict(device_id=0, width=1280, height=720, fps=30, auto_resolution=True),
            'wrist': dict(device_id=1, width=640, height=480, fps=30, auto_resolution=True),
        })

    def test_dshow_duplicate_names_and_format_rates(self):
        devices = [Mock(cam_idx=i, cam_name=name, backend=cv2.CAP_DSHOW)
                   for i, name in enumerate(('USB', 'Other', 'USB'))]
        devices.insert(0, Mock(cam_idx=0, cam_name='USB', backend=cv2.CAP_MSMF))
        options = """
        pixel_format=yuyv422 min s=1920x1080 fps=5 max s=1920x1080 fps=15
        vcodec=mjpeg min s=1920x1080 fps=5 max s=1920x1080 fps=29.97
        vcodec=mjpeg min s=1728x972 fps=30 max s=1728x972 fps=60
        """
        with (patch.object(modes.sys, 'platform', 'win32'),
              patch.object(modes.subprocess, 'CREATE_NO_WINDOW', 0, create=True),
              patch.object(cv2.videoio_registry, 'enumerateDevices', return_value=devices, create=True),
              patch.object(modes.subprocess, 'run', return_value=Mock(stderr=options)) as run):
            self.assertEqual(modes.driver_modes(2), {(1920, 1080): 29.97, (1728, 972): 60})
            args = run.call_args.args[0]
            self.assertEqual(args[args.index('-video_device_number') + 1], '1')
            self.assertEqual(args[-1], 'video=USB')
            run.side_effect = FileNotFoundError
            self.assertEqual(modes.driver_modes(2), {})

    @patch.object(modes, 'driver_modes', return_value={})
    @patch.object(modes, 'capture')
    def test_fallback_reads_real_dimensions_instead_of_requested(self, capture, _):
        cap = capture.return_value
        cap.get.side_effect = lambda key: 1280 if key == cv2.CAP_PROP_FRAME_WIDTH else 720
        cap.read.return_value = True, np.empty((600, 800, 3), dtype=np.uint8)
        self.assertEqual(modes.detect(self.pair.chest.cfg, threading.Event()), {(800, 600): None})
        cap.release.assert_called_once()

    def test_rate_gap_and_stalled_tail(self):
        def passes(times):
            return modes.measure(times, 0, 2, 30)[1]
        self.assertTrue(passes([i / 29.97 for i in range(60)]))
        self.assertFalse(passes([i / 25 for i in range(50)]))
        self.assertFalse(passes([i / 60 for i in range(60)]))
        self.assertFalse(passes([i / 32 for i in range(64) if not 20 <= i < 24]))
        self.assertFalse(passes([]))

    @patch.object(modes, 'detect', return_value={(3840, 2160): 15, (1920, 1080): 30, (1280, 720): 60})
    def test_maximum_combined_pixels_and_shared_bandwidth_fallback(self, detect):
        pair = self.pair
        attempts = []

        def trial():
            attempts.append((pair.chest.cfg.width, pair.wrist.cfg.width))
            return len(attempts) == 3

        with patch.object(pair, '_test_combination', trial), patch.object(pair, 'stop') as stop:
            pair.start()
        self.assertEqual(attempts, [(1920, 1920), (1920, 1280), (1280, 1920)])
        self.assertEqual(stop.call_count, 2)
        self.assertEqual(detect.call_count, 2)

    @patch.object(modes, 'detect', return_value={(1920, 1080): None, (640, 480): 30})
    def test_manual_never_substituted_and_no_silent_low_fps_fallback(self, detect):
        pair = self.pair
        pair.wrist.cfg.auto_resolution = False
        with (patch.object(pair, '_test_combination', return_value=False) as test,
              self.assertRaisesRegex(RuntimeError, '手动选择')):
            pair.start()
        self.assertEqual(test.call_count, 2)
        self.assertEqual(pair.wrist.cfg.width, 640)
        detect.assert_called_once_with(pair.chest.cfg, pair.cancel)

    @patch.object(modes, 'detect', return_value={(1920, 1080): 30, (1280, 720): 30})
    def test_second_open_fails_then_lower_first_camera_succeeds(self, _):
        pair = self.pair
        chest, wrist = pair.chest, pair.wrist
        with (patch.object(chest, 'start'), patch.object(chest, 'stop') as close_chest,
              patch.object(wrist, 'stop') as close_wrist,
              patch.object(wrist, 'start', side_effect=[modes.CameraOpenError(1), None]),
              patch.object(pair.cancel, 'wait'), patch.object(chest, 'end_sample', return_value=True),
              patch.object(wrist, 'end_sample', return_value=True)):
            pair.start()
        close_chest.assert_called_once()
        close_wrist.assert_called_once()
        self.assertEqual((chest.cfg.width, wrist.cfg.width), (1280, 1920))

    def test_sampling_both_live_streams_rejects_wrong_size_and_slow_manual_or_auto(self):
        pair = self.pair
        chest, wrist = pair.chest, pair.wrist

        def wait(duration):
            if duration == 2.0:
                for cam, rate in ((chest, 30), (wrist, 15)):
                    self.assertTrue(cam.start.called)
                    cam._samples.extend((i / rate, True) for i in range(2 * rate))

        with (patch.object(chest, 'start'), patch.object(wrist, 'start'),
              patch.object(pair.cancel, 'wait', wait),
              patch('collect.core.camera.time.perf_counter', side_effect=[0., 2.] * 2)):
            self.assertFalse(pair._test_combination())
            self.assertEqual(wrist.measured_fps, 15)
            chest.cfg.auto_resolution = wrist.cfg.auto_resolution = False
            with self.assertRaisesRegex(RuntimeError, '15.0 FPS'):
                pair.start()
            self.assertFalse(pair.is_ready)

        def read():
            wrist._running = False
            return True, np.zeros((24, 32, 3), np.uint8)

        wrist._running = True
        wrist._cap = Mock(read=read)
        wrist.begin_sample()
        with patch('collect.core.camera.time.perf_counter', return_value=0.5):
            wrist._loop()
        self.assertEqual(wrist._samples, [(0.5, False)])
        self.assertFalse(wrist.end_sample(0., 2.))

    @patch.object(modes, 'driver_modes', return_value={(1280, 720): 25})
    def test_no_advertised_30fps_modes(self, _):
        with self.assertRaisesRegex(RuntimeError, '30 FPS'):
            self.pair.start()

class TestConfiguredModes(unittest.TestCase):
    @staticmethod
    def group(count):
        return cameras_from_config({
            f'view_{i}': dict(device_id=i, width=640, height=480, fps=30, auto_resolution=True)
            for i in range(count)
        })

    def test_lazy_order_matches_full_ranking(self):
        group = self.group(4)
        views = list(group.devices.values())
        for cam in views:
            cam.modes = {(640, 480): 30, (1280, 720): 30, (960, 960): 30}
        def rank(sizes):
            areas = list(map(modes.pixels, sizes))
            return sum(areas), min(areas), sizes
        expected = sorted(itertools.product(*(c.modes for c in views)), key=rank, reverse=True)
        self.assertEqual(list(modes.combinations(views)), expected)

    def test_single_view_and_many_candidates(self):
        for n in (1, 8):
            views = list(self.group(n).devices.values())
            for cam in views:
                cam.modes = {size: None for size in modes.COMMON_SIZES}
            first = next(modes.combinations(views))
            self.assertEqual(first, (max(modes.COMMON_SIZES, key=modes.pixels),) * n)

    @patch.object(modes, 'detect', return_value={(1920, 1080): 30, (1280, 720): 30})
    def test_third_open_failure_skips_all_suffixes_and_preserves_manual(self, detect):
        group = self.group(3)
        a, b, c = group.devices.values()
        b.cfg.auto_resolution = False
        starts = []
        for cam in group.devices.values():
            cam.start = Mock()
            cam.stop = Mock()
            cam.end_sample = Mock(return_value=True)
        def start_last():
            starts.append((a.cfg.width, b.cfg.width, c.cfg.width))
            if len(starts) == 1:
                raise modes.CameraOpenError(c.cfg.device_id)
        c.start.side_effect = start_last
        with patch.object(group.cancel, 'wait'):
            group.start()
        self.assertEqual(starts, [(1920, 640, 1920), (1280, 640, 1920)])
        self.assertEqual(detect.call_count, 2)
        for cam in group.devices.values():
            cam.stop.assert_called_once()
            cam.end_sample.assert_called_once()

    def test_cancel_releases_all_and_slow_third_manual_fails(self):
        group = self.group(3)
        for i, cam in enumerate(group.devices.values()):
            cam.cfg.auto_resolution = False
            cam.measured_fps = 30 if i != 2 else 15
            cam.start = Mock()
            cam.stop = Mock()
            cam.end_sample = Mock(return_value=i != 2)
        with patch.object(group.cancel, 'wait'):
            with self.assertRaisesRegex(RuntimeError, 'view_2 15.0 FPS'):
                group.start()
        with patch.object(group.cancel, 'wait', side_effect=lambda _: group.cancel.set()):
            with self.assertRaises(InterruptedError):
                group.start()
        for cam in group.devices.values():
            self.assertEqual(cam.stop.call_count, 2)
            cam.end_sample.assert_called_once()

    def test_first_device_failure_is_not_retried(self):
        group = self.group(1)
        cam = group.devices['view_0']
        cam.start = Mock(side_effect=modes.CameraOpenError(0))
        cam.stop = Mock()
        with patch.object(modes, 'detect', return_value={(1280, 720): 30, (640, 480): 30}):
            with self.assertRaises(modes.CameraOpenError):
                group.start()
        cam.start.assert_called_once()
        cam.stop.assert_called_once()
