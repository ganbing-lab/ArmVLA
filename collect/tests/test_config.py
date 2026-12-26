"""录制目录和串口配置的回归测试。"""

import unittest
from pathlib import Path
from unittest.mock import patch

from collect.config import CONFIG_PATH, load_config, resolve_dataset_dir
from collect.core.servo import load_from_config


class TestDatasetDirectory(unittest.TestCase):
    def test_default_directory_is_inside_repository(self):
        expected = Path(CONFIG_PATH).parent.parent / 'dataset' / 'raw'
        self.assertEqual(Path(resolve_dataset_dir(load_config())), expected)

    def test_duplicate_view_is_not_silently_overwritten(self):
        from unittest.mock import mock_open
        yaml = "cameras:\n  top: {device_id: 0}\n  top: {device_id: 1}\n"
        with patch('builtins.open', mock_open(read_data=yaml)):
            with self.assertRaisesRegex(ValueError, 'top'):
                load_config()

    def test_custom_directory_is_relative_to_config_file(self):
        config_path = Path(CONFIG_PATH).parent / 'custom' / 'config.yaml'
        config = {'recording': {'output_dir': 'recordings'}}
        self.assertEqual(
            Path(resolve_dataset_dir(config, config_path)),
            config_path.parent / 'recordings',
        )


class TestSerialPort(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('collect.core.servo.FeedbackViewer'))

    @patch('collect.core.servo.serial.Serial')
    def test_selected_port_overrides_yaml_default(self, serial_open):
        config = load_config()['serial']
        selected_port = 'COM42' if config['port'] != 'COM42' else 'COM43'
        load_from_config(port=selected_port)
        serial_open.assert_called_once_with(
            selected_port, config['baudrate'], timeout=config['timeout'],
            write_timeout=config['timeout']
        )

    @patch('collect.core.servo.serial.Serial')
    def test_no_override_uses_yaml_port(self, serial_open):
        config = load_config()['serial']
        load_from_config()
        serial_open.assert_called_once_with(
            config['port'], config['baudrate'], timeout=config['timeout'],
            write_timeout=config['timeout']
        )
