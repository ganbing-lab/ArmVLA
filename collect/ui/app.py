"""
示教采集控制界面（tkinter）

布局：
  左栏  -- 系统状态 + 连接控制
  中栏  -- 实时关节位置、速度、电流、负载
  右栏  -- 相机预览（按配置顺序排列）
  底栏  -- 语言指令输入 + 录制按钮 + episode 列表

运行：python -m collect.ui.app
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
import time
import os
import sys
import json
from queue import Empty, SimpleQueue
from typing import Optional
import math

# 确保可以 import collect.core
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageTk
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

from collect.services.session import RecordingJob, release_devices
from collect.config import CONFIG_PATH, load_config, resolve_dataset_dir
from collect.ui.serial_port import port_selector
from collect.timestamps import joint_names
from collect.core.servo import load_from_config
from collect.core.mirror import MirrorController
from collect.core.camera import cameras_from_config
from collect.core.camera_modes import pixels
from collect.core.recorder import EpisodeRecorder


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------

class App(tk.Tk):

    PREVIEW_W = 320
    PREVIEW_H = 240
    AUTO = '自动'
    _pending_cameras = None
    _scan_only = False
    UPDATE_MS = 100   # UI 刷新间隔（ms）

    @staticmethod
    def _camera_label(name):
        return {'chest': '胸口', 'wrist': '腕部'}.get(name, str(name))

    def _camera_pages(self, parent, names):
        """Keep controls and views accessible on a laptop as more devices are added."""
        if len(names) <= 4:
            yield parent, names
            return
        tabs = ttk.Notebook(parent)
        self._camera_tabs.append(tabs)
        tabs.bind('<<NotebookTabChanged>>', self._sync_camera_page)
        tabs.pack(fill='both', expand=True)
        for start in range(0, len(names), 4):
            page = tk.Frame(tabs, bg='#1e1e1e')
            tabs.add(page, text=f'{start+1}–{min(start+4, len(names))}')
            yield page, names[start:start+4]

    def _sync_camera_page(self, event):
        index = event.widget.index('current')
        for tabs in self._camera_tabs:
            if tabs is not event.widget and tabs.index('current') != index:
                tabs.select(index)

    def __init__(self):
        super().__init__()
        self.title('机械臂数据采集系统')
        self.resizable(True, True)
        self.configure(bg='#1e1e1e')

        self.cfg = load_config(CONFIG_PATH)

        # 状态
        self._connected   = False
        self._bus         = None
        self._executor    = None
        self._controller  = None
        self._mirror_map  = None
        self._mirror_errors: SimpleQueue[Exception] = SimpleQueue()
        self._mirror: Optional[MirrorController]  = None
        self._mirroring = False
        self._cameras                             = None
        self._camera_starting = False
        self._camera_start_result = SimpleQueue()
        self._camera_start_thread = None
        self._closing = False
        self._record_job: Optional[RecordingJob] = None
        self._close_after_save = False
        self._close_error = None
        self._recorder: Optional[EpisodeRecorder] = None

        self._status_msg  = tk.StringVar(value='未连接')
        self._rec_state   = tk.StringVar(value='[ ] 未录制')
        self._elapsed_var = tk.StringVar(value='00:00')
        self._frame_var   = tk.StringVar(value='0 帧')
        self._language    = tk.StringVar()
        self._task        = tk.StringVar(value='pick_place')

        self._joint_names = joint_names(self.cfg)
        self._joint_vars = []
        self._camera_tabs = []

        self._build_ui()
        self.protocol('WM_DELETE_WINDOW', self._on_close)
        self._tick()   # 启动 UI 刷新循环

    # ------------------------------------------------------------------
    # 界面构建
    # ------------------------------------------------------------------

    def _build_ui(self):
        # --- 顶部状态栏 ---
        topbar = tk.Frame(self, bg='#2d2d2d', pady=4)
        topbar.pack(fill='x', side='top')
        self._status_label = tk.Label(topbar, textvariable=self._status_msg,
                 bg='#2d2d2d', fg='#aaaaaa', font=('Consolas', 10))
        tk.Label(topbar, textvariable=self._rec_state,
                 bg='#2d2d2d', fg='#ff5555', font=('Consolas', 10, 'bold')).pack(side='right', padx=12)

        self._status_label.pack(side='left', padx=12)

        # Reserve space for recording controls before allocating the resizable previews.
        bar = self._build_bottom_bar()
        body = tk.Frame(self, bg='#1e1e1e')
        body.pack(fill='both', expand=True, padx=8, pady=8)
        left = self._build_left_panel(body)
        center = self._build_center_panel(body)
        self._build_right_panel(body)

        self.update_idletasks()
        controls_h = max(left.winfo_reqheight(), center.winfo_reqheight())
        controls_w = left.winfo_reqwidth() + center.winfo_reqwidth()
        columns = min(2, len(self._preview_labels))
        # Budget for panel borders and spacing, plus half a preview per column.
        self.minsize(max(bar.winfo_reqwidth(), controls_w + 56 + columns * (self.PREVIEW_W // 2)),
                     topbar.winfo_reqheight() + controls_h + bar.winfo_reqheight() + 16)
        # Leave room for window borders, title bar and taskbar on smaller screens.
        width = min(self.winfo_reqwidth(), self.winfo_screenwidth() - 32)
        height = min(self.winfo_reqheight(), self.winfo_screenheight() - 96)
        self.geometry(f'{width}x{height}')

    def _build_left_panel(self, parent):
        frm = tk.LabelFrame(parent, text=' 连接 ', bg='#1e1e1e', fg='#cccccc',
                            font=('Consolas', 10), bd=1, relief='solid')
        frm.pack(side='left', fill='y', padx=(0, 6))

        # 串口
        tk.Label(frm, text='串口', bg='#1e1e1e', fg='#888888',
                 font=('Consolas', 9)).grid(row=0, column=0, sticky='w', padx=8, pady=(8,2))
        self._port_var = tk.StringVar(value=self.cfg['serial']['port'])
        self._port_selector = port_selector(frm, self._port_var, width=10)
        self._port_selector.grid(row=0, column=1, padx=8, pady=(8,2))

        # 连接按钮
        self._btn_connect = tk.Button(
            frm, text='连接', width=12,
            bg='#3a7bd5', fg='white', relief='flat', cursor='hand2',
            font=('Consolas', 10, 'bold'),
            command=self._on_connect
        )
        self._btn_connect.grid(row=1, column=0, columnspan=2, padx=8, pady=6)

        # 模仿控制不依赖相机；连接串口后可直接开始，不会创建录制文件。
        self._btn_mirror = tk.Button(
            frm, text='开始模仿', width=12,
            bg='#27ae60', fg='white', relief='flat', cursor='hand2',
            font=('Consolas', 10, 'bold'), state='disabled',
            command=self._on_toggle_mirror,
        )
        self._btn_mirror.grid(row=2, column=0, columnspan=2, padx=8, pady=6)

        sep = ttk.Separator(frm, orient='horizontal')
        sep.grid(row=3, column=0, columnspan=2, sticky='ew', padx=4, pady=4)

        tk.Label(frm, text='相机设备编号（仅录制需要）', bg='#1e1e1e', fg='#888888',
                 font=('Consolas', 9)).grid(row=4, column=0, columnspan=2,
                                            sticky='w', padx=8, pady=(4, 2))

        settings = self.cfg.get('cameras') or {}
        if not isinstance(settings, dict):
            raise ValueError('cameras 必须是以视角名为键的映射')
        device_ids = set(range(10))
        for cfg in settings.values():
            device_id = cfg.get('device_id') if isinstance(cfg, dict) else None
            if type(device_id) is int and device_id >= 0:
                device_ids.add(device_id)
        self._camera_device_selectors = {}
        self._resolution_selectors = {}
        self._resolution_labels = {}
        controls = tk.Frame(frm, bg='#1e1e1e')
        controls.grid(row=5, column=0, columnspan=2, sticky='ew')
        for page, names in self._camera_pages(controls, list(settings)):
            page.columnconfigure(0, weight=1)
            for index, name in enumerate(names):
                row = 2 * index
                tk.Label(page, text=self._camera_label(name), bg='#1e1e1e', fg='#aaaaaa',
                         font=('Consolas', 9), wraplength=125).grid(
                             row=row, column=0, sticky='w', padx=8, pady=2)
                selector = ttk.Combobox(page, values=sorted(device_ids), state='readonly', width=5)
                selector.grid(row=row, column=1, padx=8, pady=2, sticky='e')
                cfg = settings[name]
                default = cfg.get('device_id') if isinstance(cfg, dict) else None
                if type(default) is int and default in device_ids:
                    selector.set(str(default))
                self._camera_device_selectors[name] = selector
                resolution = ttk.Combobox(page, width=14)
                resolution.grid(row=row + 1, column=0, columnspan=2, padx=8, pady=2, sticky='ew')
                self._resolution_selectors[name] = resolution
                self._reset_resolution(name)
                selector.bind('<<ComboboxSelected>>', lambda _, key=name: self._reset_resolution(key))

        self._btn_scan = tk.Button(
            frm, text='检测分辨率', width=12, bg='#444444', fg='white', relief='flat',
            command=lambda: self._on_toggle_camera(scan_only=True))
        self._btn_scan.grid(row=6, column=0, columnspan=2, padx=8, pady=4)

        self._btn_camera = tk.Button(
            frm, text='开启相机', width=12,
            bg='#444444', fg='white', relief='flat', cursor='hand2',
            font=('Consolas', 10),
            command=self._on_toggle_camera
        )
        self._btn_camera.grid(row=7, column=0, columnspan=2, padx=8, pady=4)
        return frm

    def _build_center_panel(self, parent):
        feedback = self.cfg['recording'].get('read_executor_feedback', True)
        title = ' 执行臂实测 ' if feedback else ' 指令目标（调试） '
        frm = tk.LabelFrame(parent, text=title, bg='#1e1e1e', fg='#cccccc',
                            font=('Consolas', 10), bd=1, relief='solid')
        frm.pack(side='left', fill='y', padx=(0, 6))
        columns = ['位置\nrad']
        if feedback:
            columns.extend(['角速度\nrad/s', '电流\nmA', '负载\n%'])
        for col, text in enumerate(columns, 1):
            tk.Label(frm, text=text, bg='#1e1e1e', fg='#bbbbbb',
                     font=('Consolas', 9)).grid(row=0, column=col, pady=4)
        for i, name in enumerate(self._joint_names, 1):
            tk.Label(frm, text='夹爪' if name == 'gripper' else name, bg='#1e1e1e', fg='#cccccc',
                     font=('Consolas', 10)).grid(row=i, column=0, padx=5)
            row = [tk.StringVar(value='-') for _ in columns]
            self._joint_vars.append(row)
            for col, var in enumerate(row, 1):
                tk.Label(frm, textvariable=var, bg='#2d2d2d', fg='#70e3ca', width=9, anchor='e',
                         font=('Consolas', 10, 'bold')).grid(row=i, column=col, padx=2, pady=4)

        return frm

    def _build_right_panel(self, parent):
        frm = tk.LabelFrame(parent, text=' 相机预览 ', bg='#1e1e1e',
                            fg='#cccccc', font=('Consolas', 10), bd=1, relief='solid')
        frm.pack(side='left', fill='both', expand=True)

        previews = tk.Frame(frm, bg='#1e1e1e')
        previews.pack(fill='both', expand=True, padx=4, pady=4)
        self._preview_labels = {}
        self._preview_images = {}
        names = list(self._camera_device_selectors)
        if not names:
            tk.Label(previews, text='未配置相机，仅支持模仿', bg='#1e1e1e', fg='#aaaaaa').pack()
            self._btn_camera.config(state='disabled')
            self._btn_scan.config(state='disabled')
        for page, views in self._camera_pages(previews, names):
            for i, name in enumerate(views):
                row, col = divmod(i, 2)
                page.rowconfigure(row, weight=1)
                page.columnconfigure(col, weight=1)
                cell = tk.Frame(page, bg='#1e1e1e')
                cell.grid(row=row, column=col, sticky='nsew', padx=4, pady=2)
                title = tk.Label(cell, text=self._camera_label(name), bg='#1e1e1e', fg='#cccccc',
                                 font=('Consolas', 10, 'bold'), wraplength=self.PREVIEW_W)
                title.pack(pady=(0, 4))
                cell.bind('<Configure>', lambda e, heading=title:
                          heading.config(wraplength=max(1, e.width - 4)))
                self._resolution_labels[name] = title
                preview = tk.Frame(cell, width=self.PREVIEW_W, height=self.PREVIEW_H)
                preview.pack(fill='both', expand=True)
                preview.pack_propagate(False)
                label = tk.Label(preview, text='相机未开启', bg='#111111', fg='#888888',
                                 font=('Consolas', 11), bd=0, padx=0, pady=0)
                label.pack(fill='both', expand=True)
                self._preview_labels[name] = label

    def _build_bottom_bar(self):
        bar = tk.Frame(self, bg='#2d2d2d', pady=6)
        bar.pack(fill='x', side='bottom')

        # --- 第一行：任务标签 + 语言指令（大输入框）---
        row1 = tk.Frame(bar, bg='#2d2d2d')
        row1.pack(fill='x', padx=12, pady=(4, 2))

        tk.Label(row1, text='任务标签:', bg='#2d2d2d', fg='#888888',
                 font=('Consolas', 10)).pack(side='left', padx=(0, 4))
        tk.Entry(row1, textvariable=self._task, width=16,
                 bg='#1e1e1e', fg='white', insertbackground='white',
                 relief='flat', font=('Consolas', 10)).pack(side='left', padx=(0, 16))

        tk.Label(row1, text='语言指令:', bg='#2d2d2d', fg='#f0a500',
                 font=('Consolas', 10, 'bold')).pack(side='left', padx=(0, 4))
        tk.Entry(row1, textvariable=self._language,
                 bg='#1e1e1e', fg='#ffffff', insertbackground='white',
                 relief='flat', font=('Consolas', 10)).pack(side='left', fill='x', expand=True, padx=(0, 12))

        # --- 第二行：录制控制 + episode 列表 ---
        row2 = tk.Frame(bar, bg='#2d2d2d')
        row2.pack(fill='x', padx=12, pady=(2, 4))

        # 录制按钮
        self._btn_record = tk.Button(
            row2, text='>> 开始录制', width=14,
            bg='#27ae60', fg='white', relief='flat', cursor='hand2',
            font=('Consolas', 11, 'bold'),
            state='disabled',
            command=self._on_toggle_record
        )
        self._btn_record.pack(side='left', padx=(0, 16))

        # 时间 + 帧数
        tk.Label(row2, textvariable=self._elapsed_var,
                 bg='#2d2d2d', fg='#55ff55',
                 font=('Consolas', 13, 'bold')).pack(side='left', padx=(0, 8))
        tk.Label(row2, textvariable=self._frame_var,
                 bg='#2d2d2d', fg='#aaaaaa',
                 font=('Consolas', 10)).pack(side='left', padx=(0, 16))

        # episode 列表（右侧）
        tk.Label(row2, text='已录制:', bg='#2d2d2d', fg='#888888',
                 font=('Consolas', 9)).pack(side='right', padx=(0, 4))
        self._episode_list = tk.Listbox(
            row2, bg='#1e1e1e', fg='#aaaaaa',
            font=('Consolas', 9), width=36, height=3,
            relief='flat', selectbackground='#3a7bd5'
        )
        self._episode_list.pack(side='right', padx=(0, 12))
        return bar

    # ------------------------------------------------------------------
    # 事件处理
    # ------------------------------------------------------------------

    def _on_connect(self):
        if self._closing:
            return
        if self._connected:
            self._disconnect()
            return
        port = self._port_var.get().strip()
        if not port:
            messagebox.showwarning('串口未填写', '请选择或输入串口号，例如 COM7。', parent=self)
            return
        try:
            bus, executor, controller, mirror_map, clamp = load_from_config(CONFIG_PATH, port=port, config=self.cfg)
            self._active_port = port
            self._bus          = bus
            self._executor     = executor
            self._controller   = controller
            self._mirror_map   = mirror_map

            # 操控臂关扭矩，执行臂开扭矩
            controller.disable_torque()
            executor.enable_torque()

            # 启动镜像
            self._mirror_errors = SimpleQueue()
            self._mirror = MirrorController(
                executor_arm=executor,
                controller_arm=controller,
                mirror_map=mirror_map,
                clamp=clamp,
                hz=self.cfg['recording']['mirror_hz'],
                read_feedback=self.cfg['recording'].get('read_executor_feedback', True),
                on_error=self._mirror_errors.put,
                gripper_control=self.cfg.get('gripper_control'),
            )
            self._mirroring = False
            self._connected = True
            self._port_selector.configure(state='disabled')
            self._btn_connect.config(text='断开', bg='#c0392b')
            self._sync_mode_controls()
            self._set_status(f'已连接 {port}；摄像头可保持关闭，点击“开始模仿”即可控制机械臂，不会录制数据。')
        except Exception as error:
            errors = [str(error), *self._release_connection(connection_failed=True)]
            self._set_status('连接失败', error=True)
            messagebox.showerror('连接失败', '\n'.join(errors))

    def _release_connection(self, *, connection_failed=False):
        try:
            errors = release_devices(self._mirror, self._executor,
                                     self._controller if connection_failed else None, self._bus)
        except TimeoutError as exc:
            self._mirroring = False
            self._sync_mode_controls()
            return [str(exc)]
        for row in self.__dict__.get('_joint_vars', []):
            for var in row:
                var.set('-')
        self._mirror = self._executor = self._controller = self._bus = self._mirror_map = None
        self._connected = False
        self._mirroring = False
        self._port_selector.configure(state='normal')
        self._btn_connect.config(text='连接', bg='#3a7bd5')
        mirror_button = self.__dict__.get('_btn_mirror')
        if mirror_button is not None:
            mirror_button.config(text='开始模仿', bg='#27ae60', state='disabled')
        self._btn_record.config(state='disabled')
        return errors

    def _disconnect(self, *, report=True):
        errors = self._release_connection()
        self._set_status('断开时出错' if errors else '已断开', error=bool(errors))
        error = self._stop_record()
        if error is not None:
            errors.append(f'录制保存失败: {error}')
        if errors and report:
            messagebox.showerror('断开时出错', '\n'.join(errors))
        return errors

    def _sync_mode_controls(self):
        connected = self._connected
        mirror_button = self.__dict__.get('_btn_mirror')
        mirroring = self.__dict__.get('_mirroring', False)
        cameras = self.__dict__.get('_cameras')
        if mirror_button is not None:
            mirror_button.config(state='normal' if connected else 'disabled')
            if connected and mirroring:
                mirror_button.config(text='停止模仿', bg='#c0392b')
            else:
                mirror_button.config(text='开始模仿', bg='#27ae60')
        recorder = self.__dict__.get('_recorder')
        can_record = connected and mirroring and cameras is not None
        recording = recorder is not None
        enabled = (can_record or recording) and not self._record_job and not self._closing
        self._btn_record.config(state='normal' if enabled else 'disabled')

    def _on_toggle_mirror(self):
        if self._closing:
            return
        if not self._mirroring and self._recorder:
            messagebox.showwarning('正在收尾', '请先等待录制停止或重试停止。')
            return
        if not self._connected or self._mirror is None:
            messagebox.showwarning('未连接', '请先连接串口。')
            return
        if self._mirroring:
            try:
                self._mirror.stop()
            except TimeoutError as exc:
                self._fault(str(exc))
                return
            error = self._stop_record()
            self._mirroring = False
            self._sync_mode_controls()
            self._set_status('模仿已停止；串口仍保持连接。')
            if error is not None:
                messagebox.showerror('录制保存失败', str(error))
            return

        try:
            self._mirror.start()
        except Exception as error:
            self._set_status(f'启动模仿失败：{error}', error=True)
            messagebox.showerror('模仿启动失败', str(error))
            return
        self._mirroring = True
        self._sync_mode_controls()
        if self._cameras is None:
            self._set_status('无摄像头模仿中；未开启录制，也不会写入数据集。')
        else:
            self._set_status('模仿中；可开始录制，或保持录制关闭。')

    def _reset_resolution(self, name):
        cfg = self.cfg['cameras'][name]
        if not isinstance(cfg, dict) or type(cfg.get('auto_resolution', True)) is not bool:
            raise ValueError(f'请检查 cameras.{name} 配置，auto_resolution 应为 true 或 false')
        selector = self._resolution_selectors[name]
        values = [self.AUTO]
        if 'width' in cfg and 'height' in cfg:
            values.append(f"{cfg['width']}x{cfg['height']}")
        selector.config(values=values)
        if not cfg.get('auto_resolution', True) and len(values) == 1:
            raise ValueError(f'cameras.{name} 手动分辨率需要 width 和 height')
        selector.set(self.AUTO if cfg.get('auto_resolution', True) else values[-1])

    def _lock_camera_options(self, locked):
        for selector in self._camera_device_selectors.values():
            selector.config(state='disabled' if locked else 'readonly')
        for selector in self._resolution_selectors.values():
            selector.config(state='disabled' if locked else 'normal')
        self._btn_scan.config(state='disabled' if locked else 'normal')
        if not locked:
            for name, title in self._resolution_labels.items():
                title.config(text=self._camera_label(name))

    def _apply_resolution(self, name, cfg):
        value = self._resolution_selectors[name].get().strip()
        cfg['auto_resolution'] = value == self.AUTO
        if not cfg['auto_resolution']:
            try:
                cfg['width'], cfg['height'] = map(int, value.lower().replace('×', 'x').split('x'))
            except ValueError:
                raise ValueError(f'{self._camera_label(name)}请选择自动或输入宽x高，例如 1280x720') from None

    def _on_toggle_camera(self, scan_only=False):
        if self._closing:
            return
        if self._camera_starting:
            self._pending_cameras.cancel.set()
            self._btn_camera.config(text='取消中…', state='disabled')
            return
        if self._cameras is None:
            selection = {
                name: selector.get() for name, selector in self._camera_device_selectors.items()
            }
            if not selection or not all(selection.values()):
                messagebox.showwarning('请选择相机', '请为每个视角选择相机设备编号。')
                return
            if len(set(selection.values())) != len(selection):
                messagebox.showwarning('相机选择重复', '不同视角不能选择同一个设备编号。')
                return
            try:
                camera_cfg = {
                    name: {**self.cfg['cameras'][name], 'device_id': int(device_id)}
                    for name, device_id in selection.items()
                }
                if not scan_only:
                    for name, cfg in camera_cfg.items():
                        self._apply_resolution(name, cfg)
                cameras = cameras_from_config(camera_cfg)
                self._active_cameras = camera_cfg
            except (KeyError, TypeError, ValueError) as error:
                messagebox.showerror('相机配置错误', f'请检查相机配置（{error}）。')
                return

            self._camera_starting = True
            self._pending_cameras = cameras
            self._scan_only = scan_only
            self._btn_camera.config(text='取消检测')
            self._lock_camera_options(True)
            for name, label in self._preview_labels.items():
                label.config(image='', text='正在连接…')
            self._set_status(f'正在连接 {len(selection)} 路相机，界面仍可响应…')
            self._sync_mode_controls()
            self._camera_start_thread = threading.Thread(
                target=self._open_cameras, args=(cameras,),
                daemon=True, name='open_cameras',
            )
            try:
                self._camera_start_thread.start()
            except RuntimeError as error:
                self._camera_starting = False
                self._btn_camera.config(text='开启相机', state='normal', bg='#444444')
                self._pending_cameras = None
                self._lock_camera_options(False)
                messagebox.showerror('相机错误', f'无法启动相机连接：{error}')
        else:
            error = self._stop_record()
            if self._recorder:
                self._close_after_save = self._record_job is not None
                if error:
                    messagebox.showerror('请重试停止录制', str(error))
                return
            try:
                self._cameras.stop()
            except Exception as exc:
                self._set_status(f'关闭相机失败，请重试：{exc}', error=True)
                self._sync_mode_controls()
                return
            else:
                self._cameras = None
                self._btn_camera.config(text='开启相机', bg='#444444')
                for label in self._preview_labels.values():
                    label.config(image='', text='相机未开启')
                self._preview_images.clear()
            if error is not None:
                messagebox.showerror('录制保存失败', str(error))
            else:
                self._set_status('相机已关闭，可以重新选择设备编号。')
            self._lock_camera_options(False)
            self._sync_mode_controls()

    def _open_cameras(self, cameras):
        error = None
        try:
            if self._scan_only:
                cameras.detect()
                cameras = None
            else:
                cameras.start()
        except Exception as exc:
            error = exc
            try:
                cameras.stop()
            except Exception as cleanup:
                error = TimeoutError(f'{exc}；相机清理失败：{cleanup}')
            else:
                cameras = None
        # Always transfer ownership to Tk, even if exit was requested meanwhile.
        self._camera_start_result.put((cameras, error))

    def _finish_camera_start(self):
        try:
            cameras, error = self._camera_start_result.get_nowait()
        except Empty:
            if self._pending_cameras and self._pending_cameras.progress and not self._closing:
                self._set_status(self._pending_cameras.progress)
            return
        pending, self._pending_cameras = self._pending_cameras, None
        self._camera_starting = False
        self._camera_start_thread = None
        if self._closing:
            self._cameras = cameras
            if cameras is not None:
                self._btn_camera.config(text='重试关闭相机', state='normal')
            return
        if pending is not None:
            for name, selector in self._resolution_selectors.items():
                modes = pending.devices[name].modes
                if modes:
                    sizes = sorted(modes, key=pixels, reverse=True)
                    selector.config(values=[self.AUTO, *(f'{w}x{h}' for w, h in sizes)])
        if error is not None and cameras is not None:
            self._cameras = cameras
            self._btn_camera.config(text='重试关闭相机', state='normal')
            self._set_status(str(error), error=True)
            return
        if cameras is None and (error is None or isinstance(error, InterruptedError)):
            self._btn_camera.config(text='开启相机', state='normal', bg='#444444')
            self._lock_camera_options(False)
            for label in self._preview_labels.values():
                label.config(image='', text='相机未开启')
            self._set_status('已取消检测' if error else '检测完成，可分别选择分辨率或保留自动。')
            self._sync_mode_controls()
            return
        if error is not None:
            self._btn_camera.config(text='开启相机', state='normal', bg='#444444')
            self._lock_camera_options(False)
            for label in self._preview_labels.values():
                label.config(image='', text='连接失败，请重试')
            self._set_status('相机连接失败；请检查编号或改选设备。', error=True)
            messagebox.showerror('相机错误', f'{error}\n请检查连接或改选设备编号。')
            self._sync_mode_controls()
            return
        self._cameras = cameras
        if pending is not None:
            for name, title in self._resolution_labels.items():
                cam = cameras.devices[name]
                width, height = cam.cfg.width, cam.cfg.height
                self._active_cameras[name].update(width=width, height=height)
                title.config(text=f'{self._camera_label(name)}  {width}×{height}  测速 {cam.measured_fps:.1f} FPS')
        for name, label in self._preview_labels.items():
            label.config(image='', text=f'等待{self._camera_label(name)}相机画面')
        self._btn_camera.config(text='关闭相机', state='normal', bg='#c0392b')
        if pending and any(None in cam.modes.values() for cam in cameras.devices.values()):
            self._set_status('已连接。驱动模式列表不完整，已从 OpenCV 实测候选中选择。')
        else:
            self._set_status(f'已连接 {len(self._preview_labels)} 路相机，请核对各视角。')
        self._sync_mode_controls()

    def _on_toggle_record(self):
        if self._closing or self._record_job:
            return
        if self._recorder:
            error = self._stop_record()
            if error is not None:
                messagebox.showerror('录制保存失败', str(error))
        else:
            self._start_record()

    def _start_record(self):
        if not self._connected:
            messagebox.showwarning('未连接', '请先连接串口')
            return
        if not self._mirroring:
            messagebox.showwarning('模仿未启动', '请先点击“开始模仿”。')
            return
        if self._cameras is None:
            messagebox.showwarning('相机未开', '录制需要相机；如果只想模仿，可以保持录制关闭。')
            return
        if not self._cameras.is_ready or self._mirror.fault:
            messagebox.showwarning('设备未就绪', self._cameras.readiness_error or '请确认关节反馈正常')
            return
        lang = self._language.get().strip()
        if not lang:
            messagebox.showwarning('缺少指令', '请输入语言指令')
            return

        try:
            config = {**self.cfg, 'cameras': self._active_cameras,
                      'serial': {**self.cfg['serial'], 'port': self._active_port}}
            self._recorder = EpisodeRecorder(
                mirror=self._mirror, cameras=self._cameras, config=config,
                output_dir=resolve_dataset_dir(self.cfg, CONFIG_PATH),
                fps=self.cfg['recording']['fps'],
            )
            job = RecordingJob(self._recorder, start_options={
                'language': lang, 'task': self._task.get().strip()})
            job.start()
        except Exception as e:
            self._recorder = None
            messagebox.showerror('录制启动失败', str(e))
            return
        self._record_job = job
        self._btn_record.config(text='正在启动…', state='disabled')
        self._rec_state.set('准备录制')

    def _stop_record(self):
        recorder = self._recorder
        if self._record_job is not None:
            self._record_job.stop_requested = True
            return None
        if recorder is None:
            return None
        try:
            recorder.freeze()
            job = RecordingJob(recorder)
            job.start()
        except Exception as exc:
            recorder.invalidate(str(exc))
            self._btn_record.config(text='重试停止', state='normal')
            return exc
        self._record_job = job
        self._rec_state.set('正在保存和校验')
        self._btn_record.config(text='保存中…', state='disabled')
        return None

    def _finish_record_job(self):
        job = self._record_job
        if job is None or job.is_alive():
            return
        job.join()
        self._record_job = None
        starting = job.start_options is not None
        if starting and not job.error:
            if job.stop_requested:
                job.recorder.invalidate('录制启动期间已请求停止')
                error = self._stop_record()
                if error:
                    self._closing = False
                    messagebox.showerror('停止失败，请重试', str(error))
            else:
                self._btn_record.config(text='[] 停止录制', bg='#c0392b', state='normal')
                self._rec_state.set('[*] 录制中')
            return
        close_cameras, self._close_after_save = self._close_after_save, False
        if job.error and job.recorder.pending_shutdown is True:
            self._closing = False
            self._btn_record.config(text='重试停止', state='normal')
            self._rec_state.set('停止未完成')
        else:
            self._recorder = None
            if not job.error and job.recorder.last_episode_dir:
                self._episode_list.insert(0, os.path.basename(job.recorder.last_episode_dir))
            self._btn_record.config(text='>> 开始录制', bg='#27ae60')
            self._rec_state.set('[ ] 未录制')
            self._elapsed_var.set('00:00')
            self._frame_var.set('0 帧')
            self._sync_mode_controls()
            if close_cameras and not self._closing:
                self._on_toggle_camera()
        if job.error:
            details = '\n'.join([str(job.error), *getattr(job.error, '__notes__', [])])
            if self._closing:
                self._close_error = details
            else:
                messagebox.showerror('录制启动失败' if starting else '录制保存失败', details)

    # ------------------------------------------------------------------
    # 定时刷新
    # ------------------------------------------------------------------

    def _fault(self, reason):
        starting = self._record_job is not None and self._record_job.start_options is not None
        if self._recorder and (starting or self._recorder.is_recording):
            self._recorder.invalidate(reason)
        errors = self._disconnect(report=False)
        self._set_status('故障，反馈失效，请检查并手动重连：' + reason + ' '.join(errors), error=True)

    def _tick(self):
        latest_error = None
        while True:
            try:
                latest_error = self._mirror_errors.get_nowait()
            except Empty:
                break
        if self._connected and self._mirroring:
            sample = self._mirror.last_sample
            last = sample[0] if sample else self._mirror.started_at
            if latest_error or self._mirror.fault:
                self._fault(str(latest_error or self._mirror.fault))
            elif time.perf_counter() - last > max(0.25, 3 * self._mirror.interval):
                self._fault('关节反馈过期')
            elif self._recorder and self._recorder.is_recording and not self._cameras.is_ready:
                self._fault(self._cameras.readiness_error or '相机画面过期')
            elif self._recorder and self._recorder.is_recording and self._recorder.recording_error:
                self._fault(self._recorder.recording_error)
        self._finish_camera_start()
        self._finish_record_job()
        if self._closing and self._finish_close():
            return
        self._update_joints()
        self._update_preview()
        self._update_recording_stats()
        self.after(self.UPDATE_MS, self._tick)

    def _update_joints(self):
        sample = self._mirror.last_readout if self._connected and self._mirroring and self._mirror else ()
        for i, row in enumerate(self._joint_vars):
            for col, var in enumerate(row):
                digits = 3 if col < 2 else 1
                var.set(f'{sample[i][col]:+.{digits}f}' if sample else '-')

    def _update_preview(self):
        if not _HAS_PIL or self._cameras is None:
            return
        for name, camera in self._cameras.devices.items():
            label = self._preview_labels[name]
            if not label.winfo_ismapped():  # Camera capture and recording run independently.
                continue
            frame = camera.grab()
            if frame is not None and time.perf_counter() - frame.timestamp > 0.5:
                label.config(image='', text=f'{self._camera_label(name)}画面过期')
                self._preview_images[name] = None
                continue
            if frame is None:
                if self._preview_images.get(name) is not None:
                    label.config(image='', text=f'等待{self._camera_label(name)}相机画面')
                    self._preview_images[name] = None
                continue
            h, w = frame.image.shape[:2]
            width = min(self.PREVIEW_W, label.winfo_width())
            height = min(self.PREVIEW_H, label.winfo_height())
            scale = min(width / w, height / h)
            img = cv2.resize(frame.image, (max(1, round(w * scale)), max(1, round(h * scale))))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(img))
            label.config(image=photo, text='')
            self._preview_images[name] = photo  # 保持 Tcl 图像引用，避免被回收

    def _update_recording_stats(self):
        if self._recorder and self._recorder.is_recording:
            sec = self._recorder.elapsed
            mm, ss = divmod(int(sec), 60)
            self._elapsed_var.set(f'{mm:02d}:{ss:02d}')
            self._frame_var.set(f'{self._recorder.frame_count} 帧')

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    def _set_status(self, msg: str, error: bool = False):
        self._status_msg.set(msg)
        self._status_label.config(fg='#ff7777' if error else '#aaaaaa')

    def _on_close(self):
        if self._closing:
            return
        if self._recorder and self._recorder.is_recording:
            if not messagebox.askyesno('录制中', '正在录制，确定退出（将自动停止录制）？'):
                return
        self._closing = True
        errors = self._disconnect(report=False)
        if errors:
            self._closing = False
            self._sync_mode_controls()
            messagebox.showerror('退出时出错', '\n'.join(errors))
            return
        self._finish_close()

    def _finish_close(self):
        if self._pending_cameras is not None:
            self._pending_cameras.cancel.set()
        if self._camera_starting or self._record_job:
            self._set_status('等待相机或录制线程结束，窗口将在资源释放后关闭。')
            return False
        if self._cameras:
            try:
                self._cameras.stop()
            except Exception as error:
                self._closing = False
                self._sync_mode_controls()
                messagebox.showerror('退出时出错', f'关闭相机失败，请重试：{error}')
                return False
        if self._close_error:
            messagebox.showerror('录制保存失败', str(self._close_error))
        self.destroy()
        return True


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    app = App()
    app.mainloop()
