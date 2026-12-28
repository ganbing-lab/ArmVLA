"""GUI regressions without showing windows or opening hardware."""

import unittest
import time
import threading
from queue import SimpleQueue
from copy import deepcopy
from unittest.mock import Mock, patch

from collect.ui.app import App
from collect.ui.dataset_viewer import DatasetViewer, load_meta


class TestCameraDeviceSelection(unittest.TestCase):
    def setUp(self):
        self.app = object.__new__(App)
        self.app.cfg = {
            'cameras': {
                'chest': {'device_id': 0, 'width': 1280, 'height': 720, 'fps': 30},
                'wrist': {'device_id': 1, 'width': 640, 'height': 480, 'fps': 30},
            }
        }
        self.chest = Mock()
        self.chest.get.return_value = '1'
        self.wrist = Mock()
        self.wrist.get.return_value = '2'
        self.app._camera_device_selectors = {'chest': self.chest, 'wrist': self.wrist}
        self.app._cameras = self.app._recorder = None
        self.app._camera_starting = False
        self.app._camera_start_result = SimpleQueue()
        self.app._record_job = self.app._close_error = None
        self.app._close_after_save = False
        self.app._camera_starting = False
        self.app._camera_start_thread = None
        self.app._closing = False
        self.app._connected = False
        self.app._btn_camera = Mock()
        self.app._btn_scan = Mock()
        self.app._resolution_selectors = {name: Mock() for name in self.app._camera_device_selectors}
        self.app._resolution_labels = {name: Mock() for name in self.app._camera_device_selectors}
        for selector in self.app._resolution_selectors.values():
            selector.get.return_value = App.AUTO
        self.app._btn_record = Mock()
        self.app._preview_labels = {'chest': Mock(), 'wrist': Mock()}
        self.app._preview_images = {'chest': None, 'wrist': None}
        for label in self.app._preview_labels.values():
            label.winfo_ismapped.return_value = True
            label.winfo_width.return_value = 400
            label.winfo_height.return_value = 300
        self.app._set_status = Mock()

    @patch('collect.ui.app.cameras_from_config')
    def test_selected_devices_are_used_and_can_be_changed_after_stopping(self, make_cameras):
        original_config = deepcopy(self.app.cfg['cameras'])
        cameras = make_cameras.return_value
        cameras.devices = {name: Mock(modes={}, measured_fps=30.) for name in self.app.cfg['cameras']}
        with patch('collect.ui.app.threading.Thread') as make_thread:
            self.app._on_toggle_camera()
        make_thread.assert_called_once()
        self.assertTrue(self.app._camera_starting)

        make_cameras.assert_called_once_with({
            'chest': {**original_config['chest'], 'device_id': 1, 'auto_resolution': True},
            'wrist': {**original_config['wrist'], 'device_id': 2, 'auto_resolution': True},
        })
        self.assertEqual(self.app.cfg['cameras'], original_config)
        cameras.start.assert_not_called()  # Opening is delegated to the worker.
        self.app._open_cameras(cameras)
        self.app._finish_camera_start()
        cameras.start.assert_called_once_with()
        self.assertIs(self.app._cameras, cameras)
        for selector in (self.chest, self.wrist):
            selector.config.assert_called_with(state='disabled')

        self.app._on_toggle_camera()
        cameras.stop.assert_called_once_with()
        self.assertIsNone(self.app._cameras)
        for selector in (self.chest, self.wrist):
            selector.config.assert_called_with(state='readonly')

    @patch('collect.ui.app.cameras_from_config')
    @patch('collect.ui.app.messagebox.showwarning')
    def test_missing_or_duplicate_selection_does_not_start_cameras(self, warning, make_cameras):
        for wrist_id in ('', '1'):
            with self.subTest(wrist_id=wrist_id):
                self.wrist.get.return_value = wrist_id
                warning.reset_mock()
                self.app._on_toggle_camera()
                warning.assert_called_once()
                make_cameras.assert_not_called()
                self.assertIsNone(self.app._cameras)

    @patch('collect.ui.app.cameras_from_config')
    @patch('collect.ui.app.messagebox.showerror')
    def test_missing_camera_config_is_reported_only_when_opening(self, dialog, make_cameras):
        del self.app.cfg['cameras']
        self.app._on_toggle_camera()

        make_cameras.assert_not_called()
        dialog.assert_called_once()
        self.assertIsNone(self.app._cameras)

    @patch('collect.ui.app.cameras_from_config')
    @patch('collect.ui.app.messagebox.showerror')
    def test_start_error_releases_cameras_and_allows_retry(self, dialog, make_cameras):
        cameras = make_cameras.return_value
        cameras.devices = {name: Mock(modes={}, measured_fps=30.) for name in self.app.cfg['cameras']}
        cameras.start.side_effect = RuntimeError('device 2 busy')
        with patch('collect.ui.app.threading.Thread'):
            self.app._on_toggle_camera()

        cameras.stop.assert_not_called()
        self.app._open_cameras(cameras)
        cameras.stop.assert_called_once_with()
        self.app._finish_camera_start()
        dialog.assert_called_once()
        self.assertIn('device 2 busy', dialog.call_args.args[1])
        self.assertIsNone(self.app._cameras)
        self.assertFalse(self.app._camera_starting)
        for selector in (self.chest, self.wrist):
            selector.config.assert_any_call(state='readonly')

    def test_third_camera_device_must_be_unique_and_is_saved(self):
        app = self.app
        app.cfg['cameras']['overhead'] = dict(device_id=8, width=640, height=480, fps=25)
        app._resolution_selectors['overhead'] = Mock()
        app._resolution_selectors['overhead'].get.return_value = '800x600'
        app._resolution_labels['overhead'] = Mock()
        app._preview_labels['overhead'] = Mock()
        extra = app._camera_device_selectors['overhead'] = Mock()
        extra.get.return_value = '1'
        with patch('collect.ui.app.messagebox.showwarning') as warn:
            app._on_toggle_camera()
            warn.assert_called_once()
        self.assertFalse(app._camera_starting)
        extra.get.return_value = '3'
        with patch('collect.ui.app.threading.Thread') as thread:
            app._on_toggle_camera()
        devices = thread.call_args.kwargs['args'][0].devices
        self.assertEqual(list(devices), ['chest', 'wrist', 'overhead'])
        self.assertEqual(devices['overhead'].cfg.device_id, 3)
        self.assertEqual(app._active_cameras['overhead']['device_id'], 3)
        self.assertEqual(app.cfg['cameras']['overhead']['device_id'], 8)
        self.assertEqual(devices['overhead'].cfg.width, 800)
        self.assertFalse(devices['overhead'].cfg.auto_resolution)
        devices['chest'].cfg.width = 1920
        devices['wrist'].cfg.width = 960
        cameras = app._pending_cameras
        with patch.object(cameras, 'start'):
            app._open_cameras(cameras)
            app._finish_camera_start()
        self.assertEqual([cfg['width'] for cfg in app._active_cameras.values()], [1920, 960, 800])
        self.assertIn('800×600', app._resolution_labels['overhead'].config.call_args.kwargs['text'])

    def test_scan_lists_modes_for_each_device_without_starting_streams(self):
        app = self.app
        with patch('collect.ui.app.threading.Thread'):
            app._on_toggle_camera(scan_only=True)
        cameras = app._pending_cameras
        with (patch('collect.core.camera_modes.detect',
                    side_effect=[{(800, 600): 30, (1920, 1080): 15}, {(640, 480): 30}]),
              patch.object(cameras, 'start') as start):
            app._open_cameras(cameras)
            app._finish_camera_start()
        start.assert_not_called()
        self.assertIsNone(app._cameras)
        app._resolution_selectors['chest'].config.assert_any_call(
            values=[App.AUTO, '1920x1080', '800x600'])
        app._resolution_selectors['wrist'].config.assert_any_call(values=[App.AUTO, '640x480'])
        app._reset_resolution('wrist')
        app._resolution_selectors['wrist'].set.assert_called_with(App.AUTO)

    def test_mixed_selection_records_actual_dimensions_and_preserves_yaml(self):
        app = self.app
        original = deepcopy(app.cfg)
        app._resolution_selectors['chest'].get.return_value = '800×600'
        with patch('collect.ui.app.threading.Thread'):
            app._on_toggle_camera()
        cameras = app._pending_cameras
        self.assertFalse(cameras.devices['chest'].cfg.auto_resolution)
        self.assertTrue(cameras.devices['wrist'].cfg.auto_resolution)
        cameras.devices['wrist'].cfg.width, cameras.devices['wrist'].cfg.height = 1920, 1080
        with patch.object(cameras, 'start'):
            app._open_cameras(cameras)
            app._finish_camera_start()
        self.assertEqual(app._active_cameras['wrist']['width'], 1920)
        self.assertEqual(app._active_cameras['wrist']['height'], 1080)
        self.assertEqual(app._active_cameras['chest']['height'], 600)
        self.assertEqual(app.cfg, original)

    @patch('collect.ui.app.messagebox.showerror')
    def test_invalid_manual_resolution_and_cancellation(self, dialog):
        app = self.app
        for bad in ('garbage', '0x480', '721x480'):
            app._resolution_selectors['wrist'].get.return_value = bad
            app._on_toggle_camera()
            self.assertFalse(app._camera_starting)
        self.assertEqual(dialog.call_count, 3)
        app._resolution_selectors['wrist'].get.return_value = App.AUTO
        with patch('collect.ui.app.threading.Thread'):
            app._on_toggle_camera()
            app._on_toggle_camera()
        app._open_cameras(app._pending_cameras)
        app._finish_camera_start()
        self.assertIsNone(app._cameras)
        self.assertFalse(app._camera_starting)
        app._btn_scan.config.assert_called_with(state='normal')
        self.assertEqual(dialog.call_count, 3)

    @patch('collect.ui.app.cv2.resize')
    @patch('collect.ui.app.cv2.cvtColor')
    @patch('collect.ui.app.ImageTk.PhotoImage', side_effect=['chest-photo', 'wrist-photo'])
    @patch('collect.ui.app.Image.fromarray')
    def test_preview_updates_both_camera_views(self, _image, _photo, _color, _resize):
        cameras = Mock()
        cameras.devices = {'chest': cameras.chest, 'wrist': cameras.wrist}
        cameras.chest.grab.return_value = Mock(image=Mock(shape=(720, 1280, 3)), timestamp=time.perf_counter())
        cameras.wrist.grab.return_value = Mock(image=Mock(shape=(480, 640, 3)), timestamp=time.perf_counter())
        self.app._cameras = cameras
        self.app._preview_images = {'chest': None, 'wrist': None}

        self.app._update_preview()

        self.assertEqual([c.args[1] for c in _resize.call_args_list], [(320, 180), (320, 240)])
        cameras.chest.grab.assert_called_once_with()
        cameras.wrist.grab.assert_called_once_with()
        self.app._preview_labels['chest'].config.assert_called_once_with(
            image='chest-photo', text='',
        )
        self.app._preview_labels['wrist'].config.assert_called_once_with(
            image='wrist-photo', text='',
        )

    @patch('collect.ui.app.cv2.resize')
    @patch('collect.ui.app.cv2.cvtColor')
    @patch('collect.ui.app.ImageTk.PhotoImage')
    @patch('collect.ui.app.Image.fromarray')
    def test_previews_fit_narrow_and_short_cells(self, _image, _photo, _color, resize):
        self.app._cameras = Mock()
        self.app._cameras.devices = {name: Mock() for name in ('chest', 'wrist')}
        self.app._preview_labels['chest'].winfo_width.return_value = 224
        self.app._preview_labels['wrist'].winfo_height.return_value = 150
        for cam, shape in zip(self.app._cameras.devices.values(), [(720, 1280, 3), (480, 640, 3)]):
            cam.grab.return_value = Mock(image=Mock(shape=shape), timestamp=time.perf_counter())
        self.app._update_preview()
        self.assertEqual([c.args[1] for c in resize.call_args_list], [(224, 126), (200, 150)])
        self.app._preview_labels['wrist'].winfo_ismapped.return_value = False
        self.app._update_preview()
        self.app._cameras.devices['wrist'].grab.assert_called_once()
        self.assertEqual(self.app._cameras.devices['chest'].grab.call_count, 2)


class TestCameraPages(unittest.TestCase):
    def test_device_controls_and_previews_change_pages_together(self):
        import tkinter as tk

        try:
            root = tk.Tk()
        except tk.TclError as error:
            if 'display' in str(error).lower():
                self.skipTest(str(error))
            raise
        self.addCleanup(root.destroy)
        root.withdraw()
        app = object.__new__(App)
        app._camera_tabs = []
        names = [f'camera_{i}' for i in range(9)]
        for _ in range(2):
            pages = list(app._camera_pages(tk.Frame(root), names))
            self.assertEqual([group for _, group in pages], [names[:4], names[4:8], names[8:]])
        settings, previews = app._camera_tabs
        root.update()
        settings.select(2)
        root.update()
        self.assertEqual(previews.index('current'), 2)
        previews.select(1)
        root.update()
        self.assertEqual(settings.index('current'), 1)


class TestConnectionCleanup(unittest.TestCase):
    def setUp(self):
        self.app = object.__new__(App)
        self.app._connected = False
        self.app._record_job = self.app._close_error = None
        self.app._close_after_save = False
        self.app._camera_starting = False
        self.app._camera_start_result = SimpleQueue()
        self.app._closing = False
        self.app._cameras = None
        self.app._port_selector = Mock()
        self.app._port_var = Mock()
        self.app._port_var.get.return_value = 'COM42'
        self.app.cfg = {'recording': {'mirror_hz': 50}}
        self.app._mirror = self.app._bus = self.app._executor = self.app._controller = None
        self.app._recorder = None
        self.app._btn_connect = Mock()
        self.app._btn_record = Mock()
        self.app._set_status = Mock()
        self.app._rec_state = Mock()
        self.app._elapsed_var = Mock()
        self.app._frame_var = Mock()
        self.app._episode_list = Mock()

    def finish_job(self):
        self.app._record_job.join(timeout=2)
        self.assertFalse(self.app._record_job.is_alive())
        self.app._finish_record_job()

    @patch('collect.ui.app.messagebox.showerror')
    def test_secondary_disk_error_cannot_drop_an_unjoined_writer(self, dialog):
        recorder = self.app._recorder = Mock(pending_shutdown=True)
        recorder.stop.side_effect = OSError('quality report failed')
        self.app._stop_record()
        self.finish_job()
        dialog.assert_called_once()
        self.assertIs(self.app._recorder, recorder)

    @patch('collect.ui.app.load_from_config')
    @patch('collect.ui.app.messagebox.showwarning')
    def test_empty_port_does_not_connect_to_configured_default(self, warning, load):
        self.app._port_var.get.return_value = '  '
        self.app._on_connect()
        warning.assert_called_once()
        load.assert_not_called()

    def test_stop_mirroring_precedes_finalization(self):
        app = self.app
        app._connected = app._mirroring = True
        effects = Mock()
        app._mirror = effects.mirror
        app._stop_record = effects.save
        effects.save.return_value = None
        app._on_toggle_mirror()
        self.assertEqual([call[0] for call in effects.mock_calls], ['mirror.stop', 'save'])
        self.assertFalse(app._mirroring)

    @patch('collect.ui.app.messagebox.showerror')
    def test_disconnect_releases_hardware_before_failed_save_dialog(self, dialog):
        app = self.app
        app._connected = True
        effects = Mock()
        app._mirror, app._executor, app._bus = effects.mirror, effects.executor, effects.bus
        app._recorder = effects.recorder
        effects.recorder.stop.side_effect = OSError('cannot save video')
        effects.attach_mock(dialog, 'dialog')
        app._disconnect()
        self.finish_job()
        self.assertEqual([item[0] for item in effects.mock_calls], [
            'mirror.stop', 'executor.disable_torque', 'bus.close', 'recorder.freeze', 'recorder.stop', 'dialog',
        ])
        self.assertFalse(app._connected)
        self.assertIsNone(app._recorder)

    @patch('collect.ui.app.load_from_config')
    @patch('collect.ui.app.messagebox.showerror')
    def test_failed_enable_attempts_to_disable_torque_and_closes_port(self, dialog, load):
        app = self.app
        effects = Mock()
        load.return_value = effects.bus, effects.executor, effects.controller, {}, {}
        effects.executor.enable_torque.side_effect = OSError('enable failed midway')
        effects.executor.disable_torque.side_effect = OSError('one disable failed')
        effects.attach_mock(dialog, 'dialog')
        app._on_connect()
        self.assertEqual([item[0] for item in effects.mock_calls], [
            'controller.disable_torque', 'executor.enable_torque', 'executor.disable_torque',
            'controller.disable_torque', 'bus.close', 'dialog',
        ])
        self.assertIsNone(app._executor)
        self.assertIsNone(app._bus)
        self.assertFalse(app._connected)

    @patch('collect.ui.app.messagebox.showerror')
    @patch('collect.ui.app.messagebox.askyesno', return_value=True)
    def test_window_close_shuts_down_hardware_before_failed_save_dialog(self, _confirm, dialog):
        app = self.app
        app._connected = True
        effects = Mock()
        app._mirror, app._executor, app._bus = effects.mirror, effects.executor, effects.bus
        app._recorder, app._cameras, app.destroy = effects.recorder, effects.cameras, effects.destroy
        effects.recorder.is_recording = True
        effects.recorder.stop.side_effect = OSError('cannot save video')
        effects.attach_mock(dialog, 'dialog')
        app._on_close()
        app.destroy.assert_not_called()
        self.finish_job()
        self.assertTrue(app._finish_close())
        self.assertEqual([item[0] for item in effects.mock_calls], [
            'mirror.stop', 'executor.disable_torque', 'bus.close', 'recorder.freeze', 'recorder.stop',
            'cameras.stop', 'dialog', 'destroy',
        ])

    def test_saving_is_nonblocking_and_cannot_start_twice(self):
        app = self.app
        release = threading.Event()
        recorder = app._recorder = Mock(last_episode_dir=None)
        recorder.stop.side_effect = lambda: release.wait(2)
        try:
            app._stop_record()
            self.assertTrue(app._record_job.is_alive())
            app._stop_record()
            app._finish_record_job()
            self.assertIs(app._recorder, recorder)
        finally:
            release.set()
            self.finish_job()
        recorder.stop.assert_called_once()
        self.assertIsNone(app._recorder)

    @patch('collect.ui.app.messagebox.showerror')
    def test_close_owns_camera_before_and_after_start_result(self, dialog):
        for queued in (True, False):
            app = self.app
            app._camera_starting = True
            app._closing = False
            app._cameras = None
            app._btn_camera = Mock()
            app.destroy = Mock()
            cameras = Mock()
            cameras.stop.side_effect = [TimeoutError('busy'), None]
            if queued:
                app._open_cameras(cameras)
            app._on_close()
            app.destroy.assert_not_called()
            if not queued:
                app._open_cameras(cameras)
            app._finish_camera_start()
            self.assertFalse(app._finish_close())
            self.assertIs(app._cameras, cameras)
            app.destroy.assert_not_called()
            app._on_close()
            app.destroy.assert_called_once()

    @patch('collect.ui.app.messagebox.showerror')
    def test_close_blocked_by_mirror_keeps_camera_result(self, dialog):
        app = self.app
        app._camera_starting = app._connected = True
        app._mirror = Mock()
        app._mirror.stop.side_effect = TimeoutError('mirror busy')
        app._btn_camera = app.destroy = Mock()
        app._preview_labels = {'chest': Mock(), 'wrist': Mock()}
        cameras = Mock()
        app._open_cameras(cameras)
        app._on_close()
        self.assertFalse(app._closing)
        app._finish_camera_start()
        self.assertIs(app._cameras, cameras)
        self.assertFalse(app._camera_starting)

    def test_live_preview_does_not_mask_video_failure(self):
        app = self.app
        app._mirror_errors = SimpleQueue()
        app._connected = app._mirroring = True
        app._mirror = Mock(last_sample=(time.perf_counter(), [0]*7), interval=.02, fault=None)
        app._cameras = Mock(is_ready=True)
        app._recorder = Mock(is_recording=True, recording_error='wrist: disk full')
        app._fault = Mock()
        app._update_preview = app._update_recording_stats = app._update_joints = app.after = Mock()
        app._tick()
        app._fault.assert_called_once_with('wrist: disk full')

    @patch('collect.ui.app.messagebox.showerror')
    @patch('collect.ui.app.EpisodeRecorder')
    def test_failed_start_retains_pending_resources(self, factory, dialog):
        app = self.app
        app._connected = app._mirroring = True
        app._cameras = Mock(is_ready=True)
        app._mirror = Mock(fault=None)
        app._active_cameras, app._active_port = {}, 'COM42'
        app.cfg.update(serial={}, recording={'fps': 30, 'output_dir': 'raw'})
        app._language = app._task = Mock()
        factory.return_value.start.side_effect = OSError('startup failure')
        factory.return_value.pending_shutdown = True
        app._start_record()
        self.finish_job()
        dialog.assert_called_once()
        self.assertIs(app._recorder, factory.return_value)

    @patch('collect.ui.app.messagebox.showerror')
    def test_disconnect_while_failed_start_is_blocked_releasing_video(self, dialog):
        from collect.core.camera import CameraConfig, DualCamera, Frame
        from collect.tests.test_recorder import FakeMirror, make_temp_dir
        import shutil
        import numpy as np
        root = make_temp_dir('_rollback_')
        self.addCleanup(shutil.rmtree, root)
        app = self.app
        app._connected = app._mirroring = True
        app._mirror = FakeMirror()
        app._mirror.fault = None
        app._mirror.stop = Mock()
        bus = app._bus = Mock()
        cfg = CameraConfig('test', 0, 64, 48, 30)
        cameras = app._cameras = DualCamera(cfg, cfg)
        app._active_cameras, app._active_port = {}, 'COM42'
        app.cfg.update(serial={}, recording={'fps': 30, 'output_dir': root})
        app._language = app._task = Mock()
        app._language.get.return_value = app._task.get.return_value = 'test'
        releasing, unblock = threading.Event(), threading.Event()
        writer = Mock()
        def slow_release():
            releasing.set()
            unblock.wait(3)
        writer.release.side_effect = slow_release
        with (patch('collect.core.camera.cv2.VideoWriter', return_value=writer),
              patch.object(cameras.wrist, 'start_recording', side_effect=OSError('wrist offline'))):
            for cam in (cameras.chest, cameras.wrist):
                cam._latest = Frame(np.zeros((48, 64, 3), dtype=np.uint8), time.perf_counter())
            app._start_record()
            try:
                self.assertTrue(releasing.wait(2))
                app._disconnect()
                bus.close.assert_called_once()
                self.assertTrue(app._record_job.is_alive())
                self.assertIsNotNone(app._recorder)
            finally:
                unblock.set()
                self.finish_job()
        self.assertIsNone(app._recorder)
        self.assertIn('wrist offline', dialog.call_args.args[1])

    @patch('collect.ui.app.messagebox.showerror')
    @patch('collect.ui.app.EpisodeRecorder')
    def test_stopping_during_start_waits_for_ownership(self, factory, dialog):
        app = self.app
        app._connected = app._mirroring = True
        app._mirror = Mock(fault=None)
        app._cameras = Mock(is_ready=True)
        app._active_cameras, app._active_port = {}, 'COM42'
        app.cfg.update(serial={}, recording={'fps': 30, 'output_dir': 'raw'})
        app._language = app._task = Mock()
        unblock = threading.Event()
        recorder = factory.return_value
        recorder.start.side_effect = lambda **kw: unblock.wait(2)
        recorder.invalid_reason = recorder.last_episode_dir = None
        app._start_record()
        app._stop_record()
        recorder.stop.assert_not_called()
        unblock.set()
        self.finish_job()
        self.finish_job()
        recorder.stop.assert_called_once()
        self.assertIsNone(app._recorder)

    @patch('collect.ui.app.messagebox.showerror')
    def test_fault_during_camera_writer_start_remains_first_cause(self, dialog):
        import json
        from pathlib import Path
        import shutil
        from collect.tests.test_recorder import FakeCameras, FakeMirror, make_temp_dir
        root = Path(make_temp_dir('_startup_fault_'))
        self.addCleanup(shutil.rmtree, root)
        app = self.app
        app._connected = app._mirroring = True
        app._mirror = FakeMirror()
        app._mirror.fault = None
        app._mirror.stop = Mock()
        cameras = app._cameras = FakeCameras()
        cameras.is_ready = True
        app._active_cameras, app._active_port = {}, 'COM42'
        app.cfg.update(serial={}, recording={'fps': 30, 'output_dir': str(root)})
        app._language = app._task = Mock()
        app._language.get.return_value = app._task.get.return_value = 'test'
        opened, release = threading.Event(), threading.Event()
        original = cameras.start_episode
        def wait_for_fault(*args, **kwargs):
            opened.set()
            release.wait(3)
            original(*args, **kwargs)
        cameras.start_episode = wait_for_fault
        app._start_record()
        try:
            self.assertTrue(opened.wait(2))
            app._fault('串口读异常')
        finally:
            release.set()
        self.finish_job()
        self.finish_job()
        ep = next(root.iterdir())
        report = json.loads((ep / 'quality.json').read_text(encoding='utf8'))
        self.assertEqual(report['reason'], '串口读异常')
        self.assertFalse((ep / 'meta.json').exists())


class TestLiveReadout(unittest.TestCase):
    def test_same_cycle_telemetry_and_disconnected_state(self):
        from collect.tests.test_mirror import make_mirror
        for feedback in (True, False):
            app = object.__new__(App)
            app._mirror, _, _ = make_mirror(read_feedback=feedback)
            app._connected = app._mirroring = True
            app._joint_vars = [[Mock() for _ in range(4 if feedback else 1)] for _ in range(2)]
            app._mirror._tick()
            app._update_joints()
            values = [v.set.call_args.args[0] for v in app._joint_vars[1]]
            self.assertEqual(values, ['+0.200', '+2.000', '+6.5', '-5.0'] if feedback else ['+0.000'])
            app._connected = False
            app._update_joints()
            for row in app._joint_vars:
                for v in row:
                    v.set.assert_called_with('-')


class TestDatasetSelection(unittest.TestCase):
    @patch('collect.ui.dataset_viewer.list_episodes', return_value=['demo'])
    @patch('collect.ui.dataset_viewer.load_meta', return_value={'task': 'demo'})
    def test_signal_selection_keeps_episode_and_edits(self, _load, _list):
        import tkinter as tk

        try:
            viewer = DatasetViewer()
        except tk.TclError as error:
            if 'display' in str(error).lower():
                self.skipTest(str(error))
            raise
        self.addCleanup(viewer.destroy)
        viewer.withdraw()
        viewer._listbox.selection_set(0)
        with patch('collect.ui.dataset_viewer.threading.Thread'), patch.object(viewer._video_preview, 'load_episode'):
            viewer._on_select()
        viewer._notes_var.set('unsaved')
        viewer._curves = {name: {'timestamp': [0, 1], 'j1': [i, i]}
                          for i, name in enumerate(('position', 'velocity', 'current', 'load'))}
        signal = viewer._signal
        signal.configure(values=list(viewer._curves), state='readonly')
        for i in (1, 2, 3, 0):
            signal.current(i)
            # A real dropdown selection also selects the entry text, claiming Tk PRIMARY.
            signal.selection_range(0, 'end')
            signal.event_generate('<<ComboboxSelected>>')
            viewer.update()
            self.assertEqual(viewer._listbox.curselection(), (0,))
            self.assertEqual(viewer._notes_var.get(), 'unsaved')
            self.assertEqual(viewer._plot._data['j1'], [i, i])

    @patch('collect.ui.dataset_viewer.save_meta')
    @patch('collect.ui.dataset_viewer.load_meta')
    def test_bad_selection_clears_previous_meta_and_blocks_save(self, load, save):
        viewer = object.__new__(DatasetViewer)
        viewer._dataset_dir = 'dataset'
        viewer._episodes = ['good', 'bad']
        viewer._listbox = Mock()
        viewer._listbox.curselection.return_value = (0,)
        viewer._cur_ep_dir = viewer._cur_meta = None
        viewer._meta_readonly_vars = {'date': Mock()}
        for attribute in ('_task_var', '_lang_var', '_notes_var', '_plot', '_signal', '_video_preview',
                          '_save_button', '_status_var'):
            setattr(viewer, attribute, Mock())
        load.side_effect = [{'task': 'previous task'}, ValueError('bad metadata')]
        with patch('collect.ui.dataset_viewer.threading.Thread'):
            viewer._on_select()
            self.assertEqual(viewer._cur_meta['task'], 'previous task')
            viewer._listbox.curselection.return_value = (1,)
            viewer._on_select()
        viewer._save_meta()
        save.assert_not_called()
        viewer._save_button.config.assert_called_with(state='disabled')
        viewer._video_preview.load_episode.assert_called_with(None)
        self.assertIsNone(viewer._cur_meta)
        self.assertIsNone(viewer._cur_ep_dir)

    @patch('collect.ui.dataset_viewer.json.load', return_value=[])
    @patch('builtins.open')
    def test_meta_must_be_a_json_object(self, _open, _load):
        with self.assertRaises(ValueError):
            load_meta('episode')
