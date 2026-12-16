"""GUI callback regressions without creating windows or opening hardware."""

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
        self.app._camera_start_state_lock = threading.Lock()
        self.app._camera_start_thread = None
        self.app._closing = False
        self.app._connected = False
        self.app._btn_camera = Mock()
        self.app._btn_record = Mock()
        self.app._preview_labels = {'chest': Mock(), 'wrist': Mock()}
        self.app._preview_images = {'chest': None, 'wrist': None}
        self.app._set_status = Mock()

    @patch('collect.ui.app.dual_camera_from_config')
    def test_selected_devices_are_used_and_can_be_changed_after_stopping(self, make_cameras):
        original_config = deepcopy(self.app.cfg['cameras'])
        cameras = make_cameras.return_value
        with patch('collect.ui.app.threading.Thread') as make_thread:
            self.app._on_toggle_camera()
        make_thread.assert_called_once()
        self.assertTrue(self.app._camera_starting)

        make_cameras.assert_called_once_with({
            'chest': {**original_config['chest'], 'device_id': 1},
            'wrist': {**original_config['wrist'], 'device_id': 2},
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

    @patch('collect.ui.app.dual_camera_from_config')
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

    @patch('collect.ui.app.dual_camera_from_config')
    @patch('collect.ui.app.messagebox.showerror')
    def test_missing_camera_config_is_reported_only_when_opening(self, dialog, make_cameras):
        del self.app.cfg['cameras']
        self.app._on_toggle_camera()

        make_cameras.assert_not_called()
        dialog.assert_called_once()
        self.assertIsNone(self.app._cameras)

    @patch('collect.ui.app.dual_camera_from_config')
    @patch('collect.ui.app.messagebox.showerror')
    def test_start_error_releases_cameras_and_allows_retry(self, dialog, make_cameras):
        cameras = make_cameras.return_value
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

    @patch('collect.ui.app.cv2.resize')
    @patch('collect.ui.app.cv2.cvtColor')
    @patch('collect.ui.app.ImageTk.PhotoImage', side_effect=['chest-photo', 'wrist-photo'])
    @patch('collect.ui.app.Image.fromarray')
    def test_preview_updates_both_camera_views(self, _image, _photo, _color, _resize):
        cameras = Mock()
        cameras.chest.grab.return_value = Mock(image='chest-frame', timestamp=time.perf_counter())
        cameras.wrist.grab.return_value = Mock(image='wrist-frame', timestamp=time.perf_counter())
        self.app._cameras = cameras
        self.app._preview_images = {'chest': None, 'wrist': None}

        self.app._update_preview()

        cameras.chest.grab.assert_called_once_with()
        cameras.wrist.grab.assert_called_once_with()
        self.app._preview_labels['chest'].config.assert_called_once_with(
            image='chest-photo', text='',
        )
        self.app._preview_labels['wrist'].config.assert_called_once_with(
            image='wrist-photo', text='',
        )


class TestConnectionCleanup(unittest.TestCase):
    def setUp(self):
        self.app = object.__new__(App)
        self.app._connected = False
        self.app._camera_start_state_lock = threading.Lock()
        self.app._camera_start_result = SimpleQueue()
        self.app._closing = False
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

    def test_secondary_disk_error_cannot_drop_an_unjoined_writer(self):
        recorder = self.app._recorder = Mock(pending_shutdown=True)
        recorder.stop.side_effect = OSError('quality report failed')
        self.assertIsInstance(self.app._stop_record(), OSError)
        self.assertIs(self.app._recorder, recorder)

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
        self.assertEqual([item[0] for item in effects.mock_calls], [
            'mirror.stop', 'executor.disable_torque', 'bus.close', 'recorder.stop', 'dialog',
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
        self.assertEqual([item[0] for item in effects.mock_calls], [
            'mirror.stop', 'executor.disable_torque', 'bus.close', 'recorder.stop',
            'cameras.stop', 'dialog', 'destroy',
        ])


class TestDatasetSelection(unittest.TestCase):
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
        for attribute in ('_task_var', '_lang_var', '_notes_var', '_plot', '_video_preview',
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
