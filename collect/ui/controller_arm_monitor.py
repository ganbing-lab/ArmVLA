"""独立的操控臂舵机放松与角度监视工具。

连接后关闭 11–17 号舵机扭矩，并定时只读当前位置。
在项目根目录运行：python -m collect.ui.controller_arm_monitor
也可以直接运行此文件。
"""

import math
import os
import sys
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from collect.config import CONFIG_PATH, load_config
from collect.ui.serial_port import port_selector
from collect.core.servo import ArmServos, FeetechBus, load_from_config


SERVO_IDS = list(range(11, 18))
REFRESH_MS = 200
READ_TIMEOUT_SEC = 0.05


class ControllerArmMonitor(tk.Tk):
    """放松操控臂舵机，并显示实时角度；不发送位置指令。"""

    def __init__(self):
        super().__init__()
        self.title('操控臂舵机放松与角度监视')
        self.minsize(620, 390)
        self.configure(bg='#1e1e1e')

        self.cfg = load_config(CONFIG_PATH)
        configured_ids = [int(sid) for sid in self.cfg['controller_servos']['ids']]
        if configured_ids != SERVO_IDS:
            raise ValueError(
                f'此监视工具只适用于舵机 11–17；当前配置为 {configured_ids}'
            )

        self.bus: Optional[FeetechBus] = None
        self.arm: Optional[ArmServos] = None
        self._connected = False
        self._refresh_job: Optional[str] = None
        self._port = tk.StringVar(value=self.cfg['serial']['port'])
        self._status = tk.StringVar(value='未连接；连接后会关闭 11–17 号舵机扭矩并只读角度。')
        self._angle_vars = {sid: tk.StringVar(value='—') for sid in SERVO_IDS}
        self._rad_vars = {sid: tk.StringVar(value='—') for sid in SERVO_IDS}
        self._build_ui()
        self.protocol('WM_DELETE_WINDOW', self._on_close)

    def _build_ui(self):
        style = ttk.Style(self)
        style.configure('TFrame', background='#1e1e1e')
        style.configure('TLabel', background='#1e1e1e', foreground='#dddddd')
        style.configure('TButton', padding=6)

        controls = ttk.Frame(self, padding=(14, 12, 14, 8))
        controls.pack(fill='x')
        ttk.Label(controls, text='串口').pack(side='left')
        self._port_selector = port_selector(controls, self._port, width=12)
        self._port_selector.pack(
            side='left', padx=(6, 12)
        )
        self._connect_button = ttk.Button(
            controls, text='连接并放松电机', command=self._connect
        )
        self._connect_button.pack(side='left')
        self._refresh_button = ttk.Button(
            controls, text='立即读取', command=self._refresh_positions, state='disabled'
        )
        self._refresh_button.pack(side='left', padx=8)
        self._disconnect_button = ttk.Button(
            controls, text='断开', command=self._disconnect, state='disabled'
        )
        self._disconnect_button.pack(side='left')

        ttk.Label(
            self,
            text='本工具只关闭扭矩并读取角度，不会使能电机、移动舵机、启动摄像头或录制数据。',
            wraplength=580,
        ).pack(anchor='w', padx=16, pady=(2, 12))

        table = ttk.LabelFrame(self, text='操控臂实时角度', padding=(12, 8))
        table.pack(fill='both', expand=True, padx=14, pady=(0, 10))
        for column, title in enumerate(('舵机', 'ID', '角度（度）', '角度（弧度）')):
            ttk.Label(table, text=title).grid(
                row=0, column=column, sticky='w', padx=10, pady=(2, 8)
            )

        names = [f'关节{i}' for i in range(1, 7)] + ['夹爪']
        for index, (servo_id, name) in enumerate(zip(SERVO_IDS, names), start=1):
            ttk.Label(table, text=name, width=18).grid(
                row=index, column=0, sticky='w', padx=10, pady=8
            )
            ttk.Label(table, text=str(servo_id), width=8).grid(
                row=index, column=1, sticky='w', padx=10, pady=8
            )
            ttk.Label(table, textvariable=self._angle_vars[servo_id], width=16).grid(
                row=index, column=2, sticky='w', padx=10, pady=8
            )
            ttk.Label(table, textvariable=self._rad_vars[servo_id], width=16).grid(
                row=index, column=3, sticky='w', padx=10, pady=8
            )
        table.columnconfigure(2, weight=1)
        table.columnconfigure(3, weight=1)

        ttk.Label(self, textvariable=self._status, wraplength=580).pack(
            fill='x', padx=16, pady=(0, 12)
        )

    def _connect(self):
        if self._connected:
            return
        port = self._port.get().strip()
        if not port:
            messagebox.showwarning('串口未填写', '请输入串口号，例如 COM7。', parent=self)
            return

        bus = None
        arm = None
        try:
            # 复用项目里的串口、舵机 ID 和角度标定；只取操控臂 11–17。
            bus, _executor, arm, _mirror_map, _clamp = load_from_config(
                CONFIG_PATH, port=port
            )
            if arm.ids != SERVO_IDS:
                raise RuntimeError(f'配置读取到的舵机 ID 不匹配：{arm.ids}')
            # 释放操控臂的舵机扭矩。本程序之后只读位置，不发送任何位置写入。
            arm.disable_torque()
        except Exception as error:
            if bus is not None:
                try:
                    bus.close()
                except Exception:
                    pass
            self._status.set(f'连接或放松电机失败：{error}')
            messagebox.showerror('连接失败', str(error), parent=self)
            return

        self.bus, self.arm = bus, arm
        self._connected = True
        self._connect_button.configure(state='disabled')
        self._port_selector.configure(state='disabled')
        self._refresh_button.configure(state='normal')
        self._disconnect_button.configure(state='normal')
        self._status.set(f'已连接 {port}；11–17 号舵机扭矩已关闭，正在只读角度。')
        self._refresh_positions()

    def _refresh_positions(self):
        if not self._connected or self.arm is None:
            return
        try:
            positions = self.arm.read_positions_rad(timeout=READ_TIMEOUT_SEC)
            missing = []
            for servo_id in SERVO_IDS:
                angle = positions.get(servo_id)
                if angle is None:
                    self._angle_vars[servo_id].set('读取失败')
                    self._rad_vars[servo_id].set('读取失败')
                    missing.append(str(servo_id))
                else:
                    self._angle_vars[servo_id].set(f'{math.degrees(angle):+.2f}°')
                    self._rad_vars[servo_id].set(f'{angle:+.4f}')
            if missing:
                self._status.set(f'电机保持放松；部分舵机暂未响应：{", ".join(missing)}。正在重试。')
            else:
                self._status.set('电机保持放松；角度每 0.2 秒自动刷新。')
        except Exception as error:
            self._status.set(f'读取角度失败，保持连接并重试：{error}')
        finally:
            if self._connected:
                self._refresh_job = self.after(REFRESH_MS, self._refresh_positions)

    def _disconnect(self):
        if self._refresh_job is not None:
            try:
                self.after_cancel(self._refresh_job)
            except tk.TclError:
                pass
            self._refresh_job = None

        errors = []
        if self.arm is not None:
            try:
                # 断开前再发一次扭矩关闭命令，确保舵机保持放松状态。
                self.arm.disable_torque()
            except Exception as error:
                errors.append(f'关闭扭矩失败：{error}')
        if self.bus is not None:
            try:
                self.bus.close()
            except Exception as error:
                errors.append(f'关闭串口失败：{error}')

        self.arm = self.bus = None
        self._connected = False
        self._connect_button.configure(state='normal')
        self._port_selector.configure(state='normal')
        self._refresh_button.configure(state='disabled')
        self._disconnect_button.configure(state='disabled')
        if errors:
            self._status.set('；'.join(errors))
            messagebox.showerror('断开时发生错误', '\n'.join(errors), parent=self)
        else:
            self._status.set('已断开；舵机扭矩保持关闭。')

    def _on_close(self):
        self._disconnect()
        self.destroy()


if __name__ == '__main__':
    ControllerArmMonitor().mainloop()
