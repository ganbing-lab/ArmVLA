"""GUI callback regressions without creating windows or opening hardware."""

import unittest
from unittest.mock import Mock, patch

from collect.ui.app import App
from collect.ui.dataset_viewer import DatasetViewer, load_meta


class TestConnectionCleanup(unittest.TestCase):
    def setUp(self):
        self.app = object.__new__(App)
        self.app._connected = False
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
