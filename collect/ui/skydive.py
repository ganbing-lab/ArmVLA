"""Screen controls and live camera previews for ChatGPT Skydive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from math import degrees
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from collect.config import CONFIG_PATH, load_config
from collect.core.camera import dual_camera_from_config
from collect.core.skydive import STEPS_DEG, SkydiveArm
from collect.ui.serial_port import port_selector


VIEW_MAX_AGE = 0.5
JOINT_LABELS = ('J1 肩旋转', 'J2 肩俯仰', 'J3 肘关节', 'J4 前臂旋转', 'J5 腕俯仰', 'J6 腕旋转')
CAMERA_LABELS = ('胸口全景', '腕部近景')


class Workbench(tk.Tk):
    def __init__(self, config, config_path, *, hardware=False):
        super().__init__()
        self.title('Arm · Skydive 操作台')
        self.geometry('1320x780')
        self.minsize(1024, 660)
        self.configure(bg='#111820')

        self.config_data = config
        self.control = SkydiveArm(config, config_path)
        self.hardware = hardware
        self.cameras = None
        self.camera_task = None
        self.camera_worker = ThreadPoolExecutor(max_workers=1) if hardware else None
        self.frames = (None, None)
        self.drawn = [None, None]
        self.photo_images = [None, None]
        self.closing = False
        self.next_poll = 0.0
        self.tick_id = None

        self.port = tk.StringVar(value=config['serial']['port'])
        self.devices = [tk.StringVar(value=str(config['cameras'][role]['device_id']))
                        for role in ('chest', 'wrist')]
        self.step = tk.IntVar(value=2)
        self.status = tk.StringVar(value='等待连接串口和相机。' if hardware else '点击「启用移动」试用按键。')
        self.state_label = tk.StringVar()
        self.readouts = {}
        self.motion_buttons = {}
        self.camera_views = []

        self._build()
        if not hardware:
            self.control.connect()
        self.bind('<Escape>', self._pause)
        self.protocol('WM_DELETE_WINDOW', self._close)
        self._tick()

    def _build(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('TFrame', background='#111820')
        style.configure('TLabel', background='#111820', foreground='#e8eef4', font=('Segoe UI', 11))
        style.configure('Heading.TLabel', font=('Segoe UI', 19, 'bold'))
        style.configure('Muted.TLabel', foreground='#a8bdcb')
        style.configure('TButton', font=('Segoe UI', 11), padding=(10, 7))
        style.configure('Stop.TButton', foreground='white', background='#963b35')
        style.map('Stop.TButton', background=[('active', '#ad4943')])
        style.configure('Horizontal.TProgressbar', background='#53cbb2', troughcolor='#243341')
        style.configure('TRadiobutton', background='#111820', foreground='#e8eef4', font=('Segoe UI', 11))
        style.map('TRadiobutton', background=[('active', '#243341')])

        shell = ttk.Frame(self, padding=16)
        shell.pack(fill='both', expand=True)
        header = ttk.Frame(shell)
        header.pack(fill='x', pady=(0, 10))
        ttk.Label(header, text='Arm · Skydive', style='Heading.TLabel').pack(side='left')
        ttk.Label(header, text='真机模式' if self.hardware else '演练模式 · 不连接硬件',
                  style='Muted.TLabel').pack(side='left', padx=16)
        ttk.Label(header, textvariable=self.state_label).pack(side='right')

        if self.hardware:
            bar = ttk.Frame(shell)
            bar.pack(fill='x', pady=(0, 10))
            ttk.Label(bar, text='串口').pack(side='left')
            self.port_input = port_selector(bar, self.port, width=8)
            self.port_input.pack(side='left', padx=6)
            self.serial_button = ttk.Button(bar, text='连接串口', command=self._serial)
            self.serial_button.pack(side='left', padx=(0, 14))
            self.device_inputs = []
            for name, device in zip(('胸口相机', '腕部相机'), self.devices):
                ttk.Label(bar, text=name).pack(side='left', padx=(0, 5))
                field = ttk.Entry(bar, textvariable=device, width=4)
                field.pack(side='left', padx=(0, 12))
                self.device_inputs.append(field)
            self.camera_button = ttk.Button(bar, text='打开相机', command=self._toggle_cameras)
            self.camera_button.pack(side='left')

        actions = ttk.Frame(shell)
        actions.pack(fill='x', pady=(0, 12))
        self.enable_button = ttk.Button(actions, text='启用移动', command=self._enable)
        self.enable_button.pack(side='left')
        self.pause_button = ttk.Button(actions, text='暂停移动 (Esc)', command=self._pause,
                                       style='Stop.TButton')
        self.pause_button.pack(side='left', padx=8)
        self.release_button = ttk.Button(actions, text='释放扭矩', command=self._release)
        self.release_button.pack(side='left')
        ttk.Label(actions, textvariable=self.status, wraplength=560).pack(
            side='left', fill='x', expand=True, padx=14)

        workspace = ttk.Frame(shell)
        workspace.pack(fill='both', expand=True)
        views = ttk.Frame(workspace)
        views.pack(side='left', fill='both', expand=True, padx=(0, 18))
        for name in CAMERA_LABELS:
            view = ttk.Frame(views)
            view.pack(fill='both', expand=True, pady=(0, 8))
            ttk.Label(view, text=name).pack(anchor='w', pady=(0, 4))
            canvas = tk.Canvas(view, bg='#0a1016', width=1, height=1, highlightthickness=0)
            canvas.pack(fill='both', expand=True)
            self.camera_views.append(canvas)

        panel = ttk.Frame(workspace)
        panel.pack(side='right', fill='y')
        steps = ttk.Frame(panel)
        steps.grid(row=0, column=0, columnspan=3, sticky='w', pady=(0, 9))
        ttk.Label(steps, text='单步角度').pack(side='left', padx=(0, 10))
        for value in STEPS_DEG:
            ttk.Radiobutton(steps, text=f'{value}°', variable=self.step, value=value).pack(
                side='left', padx=(0, 10))

        for row, (sid, title) in enumerate(zip(self.control.ids, (*JOINT_LABELS, '夹爪')), 1):
            info = ttk.Frame(panel)
            info.grid(row=row, column=0, sticky='ew', padx=(0, 10), pady=4)
            ttk.Label(info, text=title, width=13).pack(side='left')
            reading = ttk.Label(info, text='—', width=9, anchor='e')
            reading.pack(side='right', padx=(4, 0))
            if not self.hardware:
                scale = ttk.Progressbar(info, maximum=100, length=34)
                scale.pack(side='right')
            else:
                scale = None
            self.readouts[sid] = (reading, scale)
            directions = (('闭合', -self.control.open_direction), ('张开', self.control.open_direction))
            if sid != self.control.gripper_id:
                directions = (('− 负向', -1), ('+ 正向', 1))
            self.motion_buttons[sid] = []
            for column, (text, direction) in enumerate(directions, 1):
                button = ttk.Button(panel, text=text, width=8,
                                    command=lambda sid=sid, direction=direction: self._jog(sid, direction))
                button.grid(row=row, column=column, sticky='ew', padx=3, pady=4)
                self.motion_buttons[sid].append(button)

    def _serial(self):
        try:
            if self.control.arm is None:
                port = self.port.get().strip()
                if not port:
                    raise ValueError('请选择或填写执行臂串口。')
                self.control.connect(port)
                self.status.set(f'{port} 已连接，已读取执行臂位置。')
            else:
                self.control.disconnect()
                self.status.set('串口已断开。')
        except Exception as error:
            self.status.set(f'串口操作失败：{error}')
        self._update_controls()

    def _toggle_cameras(self):
        if self.camera_task is not None:
            return
        if self.cameras is not None:
            paused = self._pause()
            self.camera_task = ('stop', self.camera_worker.submit(self.cameras.stop))
            if paused:
                self.status.set('正在关闭相机…')
        else:
            try:
                ids = [int(device.get()) for device in self.devices]
                if min(ids) < 0 or len(set(ids)) != 2:
                    raise ValueError('相机编号必须是不同的非负整数。')
                config = deepcopy(self.config_data['cameras'])
                for role, device_id in zip(('chest', 'wrist'), ids):
                    config[role]['device_id'] = device_id
                self.cameras = dual_camera_from_config(config)
            except ValueError as error:
                self.status.set(str(error))
                return
            self.camera_task = ('start', self.camera_worker.submit(self.cameras.start))
            self.status.set('正在打开相机…')
        self._update_controls()

    def _finish_camera_task(self):
        if self.camera_task is None:
            return
        operation, task = self.camera_task
        if not task.done():
            return
        self.camera_task = None
        try:
            task.result()
        except Exception as error:
            self.status.set(f'相机操作失败：{error}')
            if operation == 'start':
                self.camera_task = ('cleanup', self.camera_worker.submit(self.cameras.stop))
            else:
                self.closing = False
        else:
            if operation != 'start':
                self.cameras = None
            if operation != 'cleanup' and not self.control.fault:
                self.status.set('相机已打开，等待两路画面。' if operation == 'start' else '相机已关闭。')

    def _live_frames(self):
        if self.cameras is None or self.camera_task is not None:
            return (None, None)
        now = time.perf_counter()
        return tuple(frame if frame is not None and now - frame.timestamp <= VIEW_MAX_AGE else None
                     for frame in self.cameras.grab_both())

    def _enable(self):
        if self.hardware and not all(self._live_frames()):
            self.status.set('等待两路实时画面后再启用移动。')
            return
        try:
            self.control.enable()
            self.status.set('移动已启用。每次点按执行一个单步动作。')
        except Exception as error:
            self.status.set(f'启用失败：{error}')
        self._update_controls()

    def _pause(self, _event=None, *, reason='移动已暂停。'):
        try:
            self.control.pause()
            self.status.set(reason)
        except Exception as error:
            self.status.set(f'已锁定操作，停止目标写入失败：{error}')
            self._update_controls()
            return False
        self._update_controls()
        return True

    def _release(self):
        try:
            self.control.release()
            self.status.set('关闭扭矩指令已发送。' if self.hardware else '演练扭矩已释放。')
        except Exception as error:
            self.status.set(f'关闭扭矩失败，请检查设备：{error}')
        self._update_controls()

    def _jog(self, sid, direction):
        if self.hardware and not all(self._live_frames()):
            self._pause(reason='画面丢失，移动已暂停。')
            return
        try:
            self.status.set(self.control.jog(sid, direction, self.step.get()))
        except Exception as error:
            self.status.set(f'操作已锁定：{error}')
        self._update_controls()

    def _tick(self):
        self.tick_id = None
        self._finish_camera_task()
        if self.closing:
            if self.cameras is None:
                if self.camera_worker is not None:
                    self.camera_worker.shutdown(wait=False)
                self.destroy()
                return
            if self.camera_task is None:
                self._toggle_cameras()
        self.frames = self._live_frames()
        if self.hardware and self.control.enabled and not all(self.frames):
            self._pause(reason='画面丢失，移动已暂停。')
        now = time.monotonic()
        if self.control.arm is not None and not self.control.fault and now >= self.next_poll:
            self.next_poll = now + 0.125
            try:
                result = self.control.poll()
                if result:
                    self.status.set(result)
            except Exception as error:
                self.status.set(f'操作已锁定：{error}')
        self._paint()
        self._update_controls()
        self.tick_id = self.after(40, self._tick)

    def _paint(self):
        for sid, (reading, progress) in self.readouts.items():
            position = self.control.positions.get(sid)
            if position is not None:
                angle = self.control.cal.enc_to_rad(sid, position)
                reading.configure(text=f'{degrees(angle):+.1f}°')
                if progress is not None:
                    lo, hi = self.control.cal.angle_limits_rad(sid)
                    progress.configure(value=100 * (angle - lo) / (hi - lo) if hi > lo else 0)
            else:
                reading.configure(text='—')

        for idx, (canvas, frame) in enumerate(zip(self.camera_views, self.frames)):
            width, height = canvas.winfo_width(), canvas.winfo_height()
            if width < 2 or height < 2:
                continue
            stamp = (frame.timestamp if frame else None, width, height)
            if stamp == self.drawn[idx]:
                continue
            self.drawn[idx] = stamp
            canvas.delete('all')
            if frame is None:
                self.photo_images[idx] = None
                text = '等待相机实时画面' if self.hardware else '演练模式 · 实机模式显示相机画面'
                canvas.create_text(width / 2, height / 2, text=text, fill='#a8bdcb', font=('Segoe UI', 13))
                continue
            image = Image.fromarray(cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB))
            image.thumbnail((width, height))
            self.photo_images[idx] = ImageTk.PhotoImage(image, master=canvas)
            canvas.create_image(width / 2, height / 2, image=self.photo_images[idx])

    def _update_controls(self):
        control = self.control
        connected = control.arm is not None
        ready = connected and not control.fault and (not self.hardware or all(self.frames))
        self.enable_button.configure(state='normal' if ready and not control.enabled else 'disabled')
        self.pause_button.configure(state='normal' if control.enabled else 'disabled')
        self.release_button.configure(state='normal' if control.torque_requested else 'disabled')
        for sid, buttons in self.motion_buttons.items():
            movable = ready and control.enabled and sid not in control.moves
            for button in buttons:
                button.configure(state='normal' if movable else 'disabled')
        if control.fault:
            state = '故障锁定 · 检查设备后重新连接'
        elif control.moves:
            active = '、'.join(map(str, control.moves))
            state = f'移动中 · ID {active}'
        elif control.enabled:
            state = '可移动'
        elif control.torque_requested:
            state = '已暂停 · 扭矩保持'
        elif connected:
            state = '待启用'
        else:
            state = '未连接'
        self.state_label.set(state)
        if self.hardware:
            self.serial_button.configure(text='断开串口' if connected else '连接串口',
                                         state='disabled' if self.closing else 'normal')
            self.port_input.configure(state='disabled' if connected or self.closing else 'normal')
            self.camera_button.configure(text='关闭相机' if self.cameras else '打开相机',
                                         state='disabled' if self.camera_task or self.closing else 'normal')
            for field in self.device_inputs:
                field.configure(state='disabled' if self.cameras or self.closing else 'normal')

    def _close(self):
        try:
            self.control.disconnect()
        except Exception as error:
            self.status.set(f'关闭失败：{error}。请检查设备并重试。')
            return
        self.closing = True
        if self.tick_id is not None:
            self.after_cancel(self.tick_id)
        self._tick()


def main():
    parser = argparse.ArgumentParser(description='Arm 的 Skydive 桌面操作台，默认进入演练模式。')
    parser.add_argument('--hardware', action='store_true', help='开放真机串口和两路相机连接')
    parser.add_argument('--config', default=CONFIG_PATH, help='Arm YAML 硬件配置路径')
    args = parser.parse_args()
    Workbench(load_config(args.config), args.config, hardware=args.hardware).mainloop()


if __name__ == '__main__':
    main()
