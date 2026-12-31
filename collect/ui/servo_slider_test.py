"""独立的执行臂舵机滑块测试工具。

在项目根目录运行：python -m collect.ui.servo_slider_test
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


class ServoSliderTest(tk.Tk):
    """独立测试执行臂七个舵机的位置控制。"""

    def __init__(self):
        super().__init__()
        self.title('执行臂舵机滑块测试')
        self.minsize(720, 490)
        self.configure(bg='#1e1e1e')

        self.cfg = load_config(CONFIG_PATH)
        self.bus: Optional[FeetechBus] = None
        self.arm: Optional[ArmServos] = None
        self.current_positions: dict[int, float] = {}
        self._connected = False
        self._torque_enabled = False
        self._torque_unknown = False
        self._updating = False
        self._bounds_applied = False
        self._bounds: Optional[tuple[float, float]] = None
        self._pending_writes: dict[int, str] = {}
        self._port = tk.StringVar(value=self.cfg['serial']['port'])
        self._min_degrees = tk.StringVar()
        self._max_degrees = tk.StringVar()
        self._status = tk.StringVar(value='先填写活动范围并应用；连接只读取位置，不使能扭矩。')
        self._values: dict[int, tk.DoubleVar] = {}
        self._labels: dict[int, tk.StringVar] = {}
        self._scales: dict[int, ttk.Scale] = {}
        self._build_ui()
        self.protocol('WM_DELETE_WINDOW', self._on_close)

    def _build_ui(self):
        style = ttk.Style(self)
        style.configure('TFrame', background='#1e1e1e')
        style.configure('TLabel', background='#1e1e1e', foreground='#dddddd')
        style.configure('TButton', padding=5)

        connection = ttk.Frame(self, padding=(14, 12, 14, 5))
        connection.pack(fill='x')
        ttk.Label(connection, text='串口').pack(side='left')
        self._port_selector = port_selector(connection, self._port, width=12)
        self._port_selector.pack(side='left', padx=(6, 12))
        self._connect_button = ttk.Button(connection, text='连接并读取位置', command=self._connect)
        self._connect_button.pack(side='left')
        self._torque_button = ttk.Button(
            connection, text='使能扭矩', command=self._toggle_torque, state='disabled'
        )
        self._torque_button.pack(side='left', padx=8)
        self._disconnect_button = ttk.Button(
            connection, text='断开', command=self._disconnect, state='disabled'
        )
        self._disconnect_button.pack(side='left')

        bounds = ttk.LabelFrame(self, text='滑块范围（度，必须按实机情况填写）', padding=8)
        bounds.pack(fill='x', padx=14, pady=7)
        ttk.Label(bounds, text='最小角度').pack(side='left')
        ttk.Entry(bounds, textvariable=self._min_degrees, width=10).pack(side='left', padx=(6, 16))
        ttk.Label(bounds, text='最大角度').pack(side='left')
        ttk.Entry(bounds, textvariable=self._max_degrees, width=10).pack(side='left', padx=6)
        self._apply_bounds_button = ttk.Button(bounds, text='应用范围', command=self._apply_bounds)
        self._apply_bounds_button.pack(side='left', padx=10)

        ttk.Label(
            self,
            text='7 个滑块分别控制执行臂 ID 1–7。先固定机械臂，设置合适范围；连接会读取当前位置。',
            wraplength=680,
        ).pack(anchor='w', padx=16, pady=(3, 8))

        rows = ttk.Frame(self, padding=(14, 0, 14, 8))
        rows.pack(fill='both', expand=True)
        servo_ids = [int(sid) for sid in self.cfg['executor_servos']['ids']]
        if len(servo_ids) != 7:
            raise ValueError('滑块测试需要配置 7 个执行臂舵机 ID。')
        names = self.cfg['executor_servos'].get('joint_names', [])
        for row, servo_id in enumerate(servo_ids):
            name = names[row] if row < len(names) else f'joint_{row + 1}'
            ttk.Label(rows, text=f'{name.upper()}  (ID {servo_id})', width=21).grid(
                row=row, column=0, sticky='w', padx=(0, 10), pady=8
            )
            value = tk.DoubleVar(value=0.0)
            self._values[servo_id] = value
            scale = ttk.Scale(
                rows, from_=-1, to=1, variable=value,
                command=lambda raw, sid=servo_id: self._on_slider(sid, raw),
                state='disabled',
            )
            scale.grid(row=row, column=1, sticky='ew', pady=8)
            self._scales[servo_id] = scale
            label = tk.StringVar(value='—')
            self._labels[servo_id] = label
            ttk.Label(rows, textvariable=label, width=12, anchor='e').grid(
                row=row, column=2, sticky='e', padx=(10, 0), pady=8
            )
        rows.columnconfigure(1, weight=1)
        ttk.Label(self, textvariable=self._status, wraplength=680).pack(
            fill='x', padx=16, pady=(0, 12)
        )

    def _apply_bounds(self):
        if self._torque_enabled or self._torque_unknown:
            self._status.set('请先关闭扭矩，再修改滑块范围。')
            return
        try:
            lo_deg = float(self._min_degrees.get())
            hi_deg = float(self._max_degrees.get())
            if not math.isfinite(lo_deg) or not math.isfinite(hi_deg) or lo_deg >= hi_deg:
                raise ValueError('请输入有限数字，且最小角度必须小于最大角度。')
        except ValueError as error:
            self._bounds_applied = False
            self._torque_button.configure(state='disabled')
            self._status.set(str(error))
            return

        lo, hi = math.radians(lo_deg), math.radians(hi_deg)
        if self._connected:
            outside = [sid for sid, angle in self.current_positions.items() if not lo <= angle <= hi]
            if outside:
                self._bounds_applied = False
                self._torque_button.configure(state='disabled')
                self._status.set(f'当前位置超出新范围（舵机 {outside}）；请调整范围后重试。')
                return

        self._bounds = (lo, hi)
        self._bounds_applied = True
        self._updating = True
        try:
            for servo_id, scale in self._scales.items():
                scale.configure(from_=lo, to=hi)
                if servo_id in self.current_positions:
                    angle = self.current_positions[servo_id]
                    self._values[servo_id].set(angle)
                    self._labels[servo_id].set(f'{math.degrees(angle):+.1f}°')
        finally:
            self._updating = False
        self._update_controls()
        self._status.set(f'滑块范围已应用：{lo_deg:g}° 到 {hi_deg:g}°。')

    def _connect(self):
        if self._connected:
            return
        port = self._port.get().strip()
        if not port:
            messagebox.showwarning('串口未填写', '请输入串口号，例如 COM7。', parent=self)
            return

        bus = None
        try:
            # 使用项目配置中的波特率、超时、校准和执行臂 ID，仅覆盖界面选中的串口。
            bus, arm, _controller, _mirror_map, _clamp = load_from_config(CONFIG_PATH, port=port, config=self.cfg)
            positions = arm.read_positions_rad()
            missing = [sid for sid in arm.ids if positions.get(sid) is None]
            if missing:
                raise RuntimeError(f'未能读取所有舵机的当前位置，失败 ID：{missing}')
        except Exception as error:
            if bus is not None:
                try:
                    bus.close()
                except Exception:
                    pass
            self._status.set(f'连接失败：{error}')
            messagebox.showerror('连接失败', str(error), parent=self)
            return

        self.bus, self.arm = bus, arm
        self.current_positions = {sid: positions[sid] for sid in arm.ids}
        self._connected = True
        self._apply_positions()
        if self._bounds_applied and self._bounds is not None:
            lo, hi = self._bounds
            if any(not lo <= angle <= hi for angle in self.current_positions.values()):
                self._bounds_applied = False
        self._connect_button.configure(state='disabled')
        self._port_selector.configure(state='disabled')
        self._disconnect_button.configure(state='normal')
        self._apply_bounds_button.configure(state='normal')
        self._update_controls()
        self._status.set(f'已连接 {port}；仅读取了位置，未核实扭矩状态。应用范围后再使能。')

    def _apply_positions(self):
        self._updating = True
        try:
            for sid, angle in self.current_positions.items():
                self._values[sid].set(angle)
                self._labels[sid].set(f'{math.degrees(angle):+.1f}°')
        finally:
            self._updating = False

    def _update_controls(self):
        within_bounds = (
            self._bounds is not None
            and all(self._bounds[0] <= angle <= self._bounds[1]
                    for angle in self.current_positions.values())
        )
        ready = self._connected and self._bounds_applied and within_bounds and not self._torque_enabled
        self._torque_button.configure(
            text='重试关闭扭矩' if self._torque_unknown else ('关闭扭矩' if self._torque_enabled else '使能扭矩'),
            state='normal' if ready or self._torque_enabled or self._torque_unknown else 'disabled',
        )
        for scale in self._scales.values():
            scale.configure(state='normal' if self._torque_enabled else 'disabled')

    def _toggle_torque(self):
        if self.arm is None or not self._bounds_applied:
            return
        if not self._torque_enabled and not self._torque_unknown:
            try:
                positions = self.arm.read_positions_rad()
                lo, hi = self._bounds
                if any(positions.get(sid) is None or not lo <= positions[sid] <= hi for sid in self.arm.ids):
                    raise ValueError('当前位置未知或超出滑块范围，请重新检查')
            except Exception as error:
                self._status.set(f'使能前复核失败：{error}')
                return
            self.current_positions = positions
            self._apply_positions()
            try:
                self.arm.enable_torque()
            except Exception as error:
                details = f'使能扭矩失败：{error}'
                try:
                    self.arm.disable_torque()
                except Exception as cleanup:
                    self._torque_unknown = True
                    details += f'；回滚失败，扭矩状态未知，请重试关闭：{cleanup}'
                self._update_controls()
                self._status.set(details)
                messagebox.showerror('使能失败', details, parent=self)
                return
            self._torque_enabled = True
            self._update_controls()
            self._status.set('已发送扭矩使能指令；拖动滑块控制对应舵机。')
            return

        self._cancel_pending_writes()
        self._torque_enabled = False
        try:
            self.arm.disable_torque()
        except Exception as error:
            self._torque_unknown = True
            self._update_controls()
            self._status.set(f'关闭扭矩失败，状态未知，请重试：{error}')
            messagebox.showerror('关闭扭矩失败', str(error), parent=self)
            return
        self._torque_unknown = False
        self._update_controls()
        self._status.set('已发送关闭扭矩指令。')

    def _on_slider(self, servo_id: int, raw_value: str):
        angle = float(raw_value)
        self._labels[servo_id].set(f'{math.degrees(angle):+.1f}°')
        if self._updating or not self._torque_enabled:
            return
        old_call = self._pending_writes.pop(servo_id, None)
        if old_call is not None:
            self.after_cancel(old_call)
        self._pending_writes[servo_id] = self.after(
            35, lambda sid=servo_id, target=angle: self._write_position(sid, target)
        )

    def _write_position(self, servo_id: int, angle: float):
        self._pending_writes.pop(servo_id, None)
        if not self._connected or not self._torque_enabled or self.arm is None:
            return
        try:
            self.arm.write_positions_rad({servo_id: angle})
        except Exception as error:
            self._status.set(f'舵机 {servo_id} 写入失败：{error}')

    def _cancel_pending_writes(self):
        for call_id in self._pending_writes.values():
            try:
                self.after_cancel(call_id)
            except tk.TclError:
                pass
        self._pending_writes.clear()

    def _disconnect(self):
        self._cancel_pending_writes()
        errors = []
        if (self._torque_enabled or self._torque_unknown) and self.arm is not None:
            try:
                self.arm.disable_torque()
            except Exception as error:
                self._torque_enabled = False
                self._torque_unknown = True
                self._update_controls()
                self._status.set(f'关闭扭矩失败，状态未知，请重试：{error}')
                if not messagebox.askyesno('关闭扭矩失败', f'{error}。扭矩状态未知，仍要关闭串口吗？',
                                           default='no', parent=self):
                    return
                errors.append(f'关闭扭矩失败：{error}')
        if self.bus is not None:
            try:
                self.bus.close()
            except Exception as error:
                errors.append(f'关闭串口失败：{error}')
        self.bus = self.arm = None
        self._connected = False
        self._torque_enabled = self._torque_unknown = False
        self._bounds_applied = False
        self.current_positions.clear()
        self._connect_button.configure(state='normal')
        self._port_selector.configure(state='normal')
        self._disconnect_button.configure(state='disabled')
        self._apply_bounds_button.configure(state='normal')
        self._torque_button.configure(state='disabled')
        for scale in self._scales.values():
            scale.configure(state='disabled')
        self._status.set('已断开' if not errors else '；'.join(errors))
        if errors:
            messagebox.showerror('断开时发生错误', '\n'.join(errors), parent=self)

    def _on_close(self):
        self._disconnect()
        if not self._connected:
            self.destroy()


if __name__ == '__main__':
    ServoSliderTest().mainloop()