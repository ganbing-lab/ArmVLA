import tkinter as tk
import unittest
from unittest.mock import patch

from serial.tools.list_ports_common import ListPortInfo

from collect.ui.serial_port import port_selector


class TestPortSelector(unittest.TestCase):
    def setUp(self):
        self.port = tk.StringVar(master=tk.Tcl(), value='COM7')
        self.scan = self.enterContext(patch('collect.ui.serial_port.list_ports.comports'))
        self.enterContext(patch('collect.ui.serial_port.ttk.Combobox'))

    def test_startup_selection(self):
        for devices, expected in [
            ([], 'COM7'), (['COM3'], 'COM3'),
            (['COM3', 'COM7'], 'COM7'), (['COM3', 'COM8'], ''),
        ]:
            with self.subTest(devices=devices):
                self.port.set('COM7')
                self.scan.return_value = [ListPortInfo(name) for name in devices]
                port_selector(None, self.port, width=10)
                self.assertEqual(self.port.get(), expected)

    def test_refresh_sorts_devices_and_preserves_manual_input_even_on_error(self):
        self.scan.side_effect = [[], [ListPortInfo('COM10'), ListPortInfo('COM2')], OSError('busy')]
        selector = port_selector(None, self.port, width=10)
        refresh = selector.configure.call_args.kwargs['postcommand']
        self.port.set('COM42')
        refresh()
        selector.configure.assert_called_with(values=['COM2', 'COM10'])
        with self.assertLogs(level='WARNING'):
            refresh()
        selector.configure.assert_called_with(values=[])
        self.assertEqual(self.port.get(), 'COM42')
