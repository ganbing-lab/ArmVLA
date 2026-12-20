"""Editable serial port picker shared by the arm tools."""

import logging
from tkinter import ttk

from serial.tools import list_ports


def port_selector(parent, variable, width):
    selector = ttk.Combobox(parent, textvariable=variable, width=width)

    def refresh():
        try:
            ports = [port.device for port in sorted(list_ports.comports())]
        except OSError as error:
            logging.warning('扫描串口失败：%s', error)
            ports = []
        selector.configure(values=ports)
        return ports

    # Only choose a default at startup. Refresh must not overwrite manual input.
    ports = refresh()
    if ports and variable.get().strip().casefold() not in {p.casefold() for p in ports}:
        variable.set(ports[0] if len(ports) == 1 else '')
    selector.configure(postcommand=refresh)
    return selector
