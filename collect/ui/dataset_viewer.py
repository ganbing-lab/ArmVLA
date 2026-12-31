"""
数据集查看 / 编辑 / 导出工具

功能：
  - 左侧列出所有已录制的 episode
  - 中间显示 meta 信息，可编辑语言指令和任务标签，保存
  - 右侧分两个 Tab：
      Tab1  关节位置、速度、电流和负载曲线（canvas 折线图）
      Tab2  视频帧预览（按轨迹选择视角，可拖进度条）
  - 底部：删除选中 episode、导出选中/全部为 zip

运行：
    uv run python -m collect.ui.dataset_viewer
"""

import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Optional, List, Dict
import threading

# 确保包路径可用
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from collect.camera_schema import camera_names
from collect.telemetry import load_telemetry
from collect.timestamps import joint_names, load_joint_table
from collect.config import load_config, resolve_dataset_dir

try:
    import cv2
    from PIL import Image, ImageTk
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

SIGNAL_LABELS = {'position': '位置 (rad)', 'velocity': '角速度 (rad/s)',
                 'current': '电流 (mA)', 'load': '负载 (%)'}
JOINT_COLORS = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db', '#9b59b6', '#1abc9c']

# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def list_episodes(dataset_dir: str) -> List[str]:
    """返回按时间倒序排列的 episode 目录名列表"""
    if not os.path.isdir(dataset_dir):
        return []
    names = [
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
        and os.path.exists(os.path.join(dataset_dir, d, 'meta.json'))
    ]
    return sorted(names, reverse=True)


def load_meta(ep_dir: str) -> dict:
    path = os.path.join(ep_dir, 'meta.json')
    with open(path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise ValueError('元数据必须是 JSON 对象')
    return meta


def save_meta(ep_dir: str, meta: dict):
    path = Path(ep_dir, 'meta.json')
    content = json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)
    with tempfile.NamedTemporaryFile(dir=ep_dir, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        pending.write_text(content, encoding='utf-8')
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def export_zip(dataset_dir, names, dest):
    """Write beside the destination. A failed export must leave any old ZIP intact."""
    root = Path(dataset_dir).resolve()
    dest = Path(dest).absolute()
    if dest.resolve().is_relative_to(root):
        raise ValueError('导出文件必须保存在 RAW 数据目录之外')
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with zipfile.ZipFile(pending, 'w', zipfile.ZIP_DEFLATED) as zf:
            for name in names:
                directory = root / name
                if not (directory / 'meta.json').is_file():
                    raise FileNotFoundError(directory / 'meta.json')
                for folder, _, files in os.walk(directory, onerror=_raise_walk_error):
                    for filename in files:
                        path = Path(folder, filename)
                        zf.write(path, path.relative_to(root))
        os.replace(pending, dest)
    finally:
        pending.unlink(missing_ok=True)


def _raise_walk_error(error):
    raise error


def load_curves(ep_dir, meta):
    """Read validated samples off the Tk thread, retaining configured joint order."""
    with open(os.path.join(ep_dir, 'config.json'), encoding='utf8') as source:
        names = joint_names(json.load(source))
    times, angles = load_joint_table(ep_dir)
    signals = {'position': angles}
    if meta.get('joint_sample_source') != 'command':
        with open(os.path.join(ep_dir, 'quality.json'), encoding='utf8') as source:
            signals.update(load_telemetry(ep_dir, meta, names, times, json.load(source)))
    return {SIGNAL_LABELS[key]: {'timestamp': times, **dict(zip(names, zip(*rows), strict=True))}
            for key, rows in signals.items()}


# ---------------------------------------------------------------------------
# 关节曲线（Canvas 折线图，不依赖 matplotlib）
# ---------------------------------------------------------------------------

class JointPlot(tk.Canvas):
    PAD_L = 75
    PAD_R = 12
    PAD_T = 12
    PAD_B = 32

    def __init__(self, master, **kw):
        super().__init__(master, bg='#111111', **kw)
        self._data: Dict[str, List[float]] = {}
        self.bind('<Configure>', lambda _: self._redraw())

    def set_data(self, joints: Dict[str, List[float]]):
        self._data = joints
        self._redraw()

    def _redraw(self):
        self.delete('all')
        if not self._data or 'timestamp' not in self._data:
            self.create_text(self.winfo_width() // 2, self.winfo_height() // 2,
                             text='无数据', fill='#555555', font=('Consolas', 11))
            return

        W = self.winfo_width()
        H = self.winfo_height()
        if W < 50 or H < 50:
            return

        pl, pr, pt, pb = self.PAD_L, self.PAD_R, self.PAD_T, self.PAD_B
        plot_w = W - pl - pr
        plot_h = H - pt - pb

        ts = self._data['timestamp']
        t_min, t_max = ts[0], ts[-1]
        t_range = max(t_max - t_min, 1e-6)

        names = [name for name in self._data if name != 'timestamp']
        all_vals = [value for name in names for value in self._data[name]]
        if not all_vals:
            return
        v_min = min(all_vals)
        v_max = max(all_vals)
        if v_min == v_max:
            # Keep constant signals (including zero-filled test data) off the plot border.
            padding = max(0.5, abs(v_min) * 0.01)
            v_min -= padding
            v_max += padding
        v_range = max(v_max - v_min, 0.01)

        # 背景网格
        for i in range(5):
            y = pt + plot_h * i / 4
            self.create_line(pl, y, W - pr, y, fill='#222222', dash=(2, 4))
            v = v_max - v_range * i / 4
            self.create_text(pl - 4, y, text=f'{v:.2f}', fill='#555555',
                             font=('Consolas', 8), anchor='e')

        # X 轴标签
        for i in range(5):
            x = pl + plot_w * i / 4
            t = t_min + t_range * i / 4
            self.create_text(x, H - pb + 10, text=f'{t:.1f}s',
                             fill='#555555', font=('Consolas', 8))

        # 折线
        for idx, name in enumerate(names):
            vals = self._data[name]
            if len(vals) != len(ts):
                continue
            color = JOINT_COLORS[idx]
            pts = []
            for t, v in zip(ts, vals):
                x = pl + (t - t_min) / t_range * plot_w
                y = pt + (1 - (v - v_min) / v_range) * plot_h
                pts.extend([x, y])
            if len(pts) >= 4:
                self.create_line(*pts, fill=color, width=1.5, smooth=False)

        # 图例
        for idx, name in enumerate(names):
            x0 = pl + idx * (plot_w / len(names))
            self.create_rectangle(x0, H - pb + 20, x0 + 10, H - pb + 28,
                                  fill=JOINT_COLORS[idx], outline='')
            self.create_text(x0 + 13, H - pb + 24, text=name,
                             fill=JOINT_COLORS[idx], font=('Consolas', 8), anchor='w')


# ---------------------------------------------------------------------------
# 视频帧预览
# ---------------------------------------------------------------------------

class VideoPreview(tk.Frame):
    PREVIEW_W = 480
    PREVIEW_H = 270

    def __init__(self, master, **kw):
        super().__init__(master, bg='#111111', **kw)
        self._ep_dir: Optional[str] = None
        self._cap: Optional['cv2.VideoCapture'] = None
        self._total_frames = 0
        self._cur_frame = 0
        self._src = tk.StringVar()

        self._build()

    def _build(self):
        ctrl = tk.Frame(self, bg='#111111')
        ctrl.pack(fill='x', padx=4, pady=4)
        self._view = ttk.Combobox(ctrl, textvariable=self._src, state='readonly', width=32)
        self._view.pack(side='left', padx=8)
        self._view.bind('<<ComboboxSelected>>', lambda _: self._on_src_change())

        panel = tk.Frame(self, width=self.PREVIEW_W, height=self.PREVIEW_H)
        panel.pack(padx=4, pady=4)
        panel.pack_propagate(False)
        self._img_label = tk.Label(panel, bg='#1a1a1a')
        self._img_label.pack(fill='both', expand=True)
        self._img_label.config(text='无视频', fg='#555555', font=('Consolas', 11))

        # 进度条
        self._slider_var = tk.IntVar(value=0)
        self._slider = tk.Scale(
            self, from_=0, to=100, orient='horizontal',
            variable=self._slider_var, bg='#111111', fg='#cccccc',
            troughcolor='#2d2d2d', highlightthickness=0,
            command=self._on_seek
        )
        self._slider.pack(fill='x', padx=4)

        self._frame_label = tk.Label(self, text='0 / 0',
                                     bg='#111111', fg='#555555',
                                     font=('Consolas', 9))
        self._frame_label.pack(pady=(0, 4))

    def load_episode(self, ep_dir: Optional[str], names=None):
        self._ep_dir = ep_dir
        views = []
        if ep_dir:
            # Older recordings may lack the camera list. Only offer local video basenames.
            if names is None:
                names = sorted(f[:-4] for f in os.listdir(ep_dir) if f.endswith('.mp4'))
            if names:
                views = camera_names(names)
        self._view.configure(values=views)
        self._src.set(self._src.get() if self._src.get() in views else (views[0] if views else ''))
        self._on_src_change()

    def _on_src_change(self):
        self._close_caps()
        self._total_frames = self._cur_frame = 0
        self._slider.config(to=0)
        self._slider_var.set(0)
        self._frame_label.config(text='0 / 0')
        self._img_label.config(image='', text='未加载视频')
        src = self._src.get()
        if not self._ep_dir or not src or not _HAS_PIL:
            return
        path = os.path.join(self._ep_dir, f'{src}.mp4')
        if not os.path.isfile(path):
            self._img_label.config(text='无视频文件')
            return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            self._img_label.config(text='无法打开视频')
            return
        self._cap = cap
        self._total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._slider.config(to=max(0, self._total_frames - 1))
        self._show_frame(0)

    def _on_seek(self, val):
        frame_idx = int(val)
        self._show_frame(frame_idx)

    def _show_frame(self, idx: int):
        cap = self._cap
        if cap is None or not _HAS_PIL:
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, img = cap.read()
        if not ret:
            return
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.PREVIEW_W, self.PREVIEW_H))
        photo = ImageTk.PhotoImage(Image.fromarray(img))
        self._img_label.config(image=photo, text='')
        self._img_label._photo = photo
        self._cur_frame = idx
        self._frame_label.config(text=f'{idx + 1} / {self._total_frames}')

    def _close_caps(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def destroy(self):
        self._close_caps()
        super().destroy()


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------

class DatasetViewer(tk.Tk):

    def __init__(self, dataset_dir=None):
        super().__init__()
        self.title('数据集查看器')
        self.configure(bg='#1e1e1e')
        self.geometry('1200x720')

        self._dataset_dir = dataset_dir or resolve_dataset_dir(load_config())
        self._episodes: List[str] = []
        self._cur_ep_dir: Optional[str] = None
        self._cur_meta: Optional[dict] = None

        self._build_ui()
        self._refresh_list()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------

    def _build_ui(self):
        # --- 顶部工具栏 ---
        toolbar = tk.Frame(self, bg='#2d2d2d', pady=5)
        toolbar.pack(fill='x', side='top')

        tk.Button(toolbar, text='刷新', command=self._refresh_list,
                  bg='#444', fg='white', relief='flat', padx=10,
                  font=('Consolas', 10), cursor='hand2').pack(side='left', padx=8)

        tk.Button(toolbar, text='导出选中', command=self._export_selected,
                  bg='#3a7bd5', fg='white', relief='flat', padx=10,
                  font=('Consolas', 10), cursor='hand2').pack(side='left', padx=4)

        tk.Button(toolbar, text='导出全部', command=self._export_all,
                  bg='#2980b9', fg='white', relief='flat', padx=10,
                  font=('Consolas', 10), cursor='hand2').pack(side='left', padx=4)

        tk.Button(toolbar, text='删除选中', command=self._delete_selected,
                  bg='#c0392b', fg='white', relief='flat', padx=10,
                  font=('Consolas', 10), cursor='hand2').pack(side='right', padx=8)

        self._status_var = tk.StringVar(value='')
        tk.Label(toolbar, textvariable=self._status_var,
                 bg='#2d2d2d', fg='#aaaaaa',
                 font=('Consolas', 9)).pack(side='right', padx=12)

        # --- 主体 ---
        pane = tk.PanedWindow(self, orient='horizontal', bg='#1e1e1e',
                              sashwidth=4, sashrelief='flat')
        pane.pack(fill='both', expand=True, padx=6, pady=6)

        # 左：episode 列表
        left = tk.Frame(pane, bg='#1e1e1e')
        pane.add(left, minsize=200, width=405)
        self._build_list_panel(left)

        # 右：详情
        right = tk.Frame(pane, bg='#1e1e1e')
        pane.add(right, minsize=600)
        self._build_detail_panel(right)

    def _build_list_panel(self, parent):
        tk.Label(parent, text='Episode 列表', bg='#1e1e1e', fg='#888888',
                 font=('Consolas', 10)).pack(anchor='w', padx=8, pady=(4, 2))

        frame = tk.Frame(parent, bg='#1e1e1e')
        frame.pack(fill='both', expand=True, padx=4)

        sb = tk.Scrollbar(frame, orient='vertical', bg='#2d2d2d')
        self._listbox = tk.Listbox(
            # Keep the episode selected when a combobox or text field claims Tk PRIMARY.
            frame, yscrollcommand=sb.set, exportselection=False,
            bg='#2d2d2d', fg='#cccccc',
            selectbackground='#3a7bd5', selectforeground='white',
            font=('Consolas', 9), relief='flat',
            activestyle='none', cursor='hand2'
        )
        sb.config(command=self._listbox.yview)
        sb.pack(side='right', fill='y')
        self._listbox.pack(side='left', fill='both', expand=True)
        self._listbox.bind('<<ListboxSelect>>', self._on_select)

        # 统计
        self._count_var = tk.StringVar(value='0 条')
        tk.Label(parent, textvariable=self._count_var,
                 bg='#1e1e1e', fg='#555555',
                 font=('Consolas', 9)).pack(anchor='w', padx=8, pady=4)

    def _build_detail_panel(self, parent):
        # 上半：meta 编辑
        meta_frm = tk.LabelFrame(parent, text=' Meta 信息 ', bg='#1e1e1e',
                                 fg='#cccccc', font=('Consolas', 10),
                                 bd=1, relief='solid')
        meta_frm.pack(fill='x', padx=4, pady=(0, 4))

        # 只读字段
        self._meta_readonly_vars: Dict[str, tk.StringVar] = {}
        readonly_keys = ['episode_id', 'date', 'duration_sec', 'num_frames', 'fps']
        readonly_labels = ['ID', '日期', '时长(s)', '帧数', 'FPS']

        for col, (key, label) in enumerate(zip(readonly_keys, readonly_labels)):
            var = tk.StringVar(value='-')
            self._meta_readonly_vars[key] = var
            tk.Label(meta_frm, text=label + ':', bg='#1e1e1e', fg='#888888',
                     font=('Consolas', 9)).grid(row=0, column=col*2, sticky='w', padx=(12, 2), pady=6)
            tk.Label(meta_frm, textvariable=var, bg='#1e1e1e', fg='#cccccc',
                     font=('Consolas', 9)).grid(row=0, column=col*2+1, sticky='w', padx=(0, 16), pady=6)

        # 可编辑字段
        edit_frm = tk.Frame(meta_frm, bg='#1e1e1e')
        edit_frm.grid(row=1, column=0, columnspan=10, sticky='ew', padx=8, pady=(0, 8))

        tk.Label(edit_frm, text='任务:', bg='#1e1e1e', fg='#888888',
                 font=('Consolas', 10)).grid(row=0, column=0, sticky='w', padx=(0, 4))
        self._task_var = tk.StringVar()
        tk.Entry(edit_frm, textvariable=self._task_var, width=18,
                 bg='#2d2d2d', fg='white', insertbackground='white',
                 relief='flat', font=('Consolas', 10)).grid(row=0, column=1, padx=(0, 16))

        tk.Label(edit_frm, text='语言指令:', bg='#1e1e1e', fg='#888888',
                 font=('Consolas', 10)).grid(row=0, column=2, sticky='w', padx=(0, 4))
        self._lang_var = tk.StringVar()
        tk.Entry(edit_frm, textvariable=self._lang_var, width=50,
                 bg='#2d2d2d', fg='white', insertbackground='white',
                 relief='flat', font=('Consolas', 10)).grid(row=0, column=3, padx=(0, 12))

        tk.Label(edit_frm, text='备注:', bg='#1e1e1e', fg='#888888',
                 font=('Consolas', 10)).grid(row=0, column=4, sticky='w', padx=(0, 4))
        self._notes_var = tk.StringVar()
        tk.Entry(edit_frm, textvariable=self._notes_var, width=24,
                 bg='#2d2d2d', fg='white', insertbackground='white',
                 relief='flat', font=('Consolas', 10)).grid(row=0, column=5, padx=(0, 12))

        self._save_button = tk.Button(edit_frm, text='保存', command=self._save_meta,
                                      bg='#27ae60', fg='white', relief='flat', padx=10,
                                      font=('Consolas', 10), cursor='hand2', state='disabled')
        self._save_button.grid(row=0, column=6, padx=4)

        # 下半：图表 + 视频（Notebook）
        nb = ttk.Notebook(parent)
        nb.pack(fill='both', expand=True, padx=4, pady=4)

        # Tab1：关节曲线
        tab_joints = tk.Frame(nb, bg='#111111')
        nb.add(tab_joints, text='  关节曲线  ')
        self._curves = {}
        self._signal = ttk.Combobox(tab_joints, state='disabled', width=20)
        self._signal.pack(anchor='w', padx=8, pady=4)
        self._signal.bind('<<ComboboxSelected>>', lambda _: self._plot.set_data(self._curves[self._signal.get()]))
        self._plot = JointPlot(tab_joints)
        self._plot.pack(fill='both', expand=True, padx=4, pady=4)

        # Tab2：视频预览
        tab_video = tk.Frame(nb, bg='#111111')
        nb.add(tab_video, text='  视频预览  ')
        self._video_preview = VideoPreview(tab_video)
        self._video_preview.pack(fill='both', expand=True)

    # ------------------------------------------------------------------
    # 逻辑
    # ------------------------------------------------------------------

    def _refresh_list(self):
        self._clear_selection_details()
        self._episodes = list_episodes(self._dataset_dir)
        self._listbox.delete(0, 'end')
        for name in self._episodes:
            try:
                label = load_meta(os.path.join(self._dataset_dir, name)).get('display_name', name)
            except (OSError, ValueError):
                label = name
            self._listbox.insert('end', label)
        self._count_var.set(f'{len(self._episodes)} 条')
        self._status_var.set(f'数据目录：{self._dataset_dir}')

    def _clear_selection_details(self):
        self._cur_ep_dir = self._cur_meta = None
        self._save_button.config(state='disabled')
        for var in self._meta_readonly_vars.values():
            var.set('-')
        for var in (self._task_var, self._lang_var, self._notes_var):
            var.set('')
        self._curves = {}
        self._signal.set('')
        self._signal.config(values=(), state='disabled')
        self._plot.set_data({})
        self._video_preview.load_episode(None)

    def _on_select(self, _event=None):
        self._clear_selection_details()
        sel = self._listbox.curselection()
        if not sel:
            return
        name = self._episodes[sel[0]]
        ep_dir = os.path.join(self._dataset_dir, name)

        try:
            meta = load_meta(ep_dir)
        except (OSError, ValueError) as error:
            self._status_var.set(f'读取 meta 失败: {error}')
            return

        self._cur_ep_dir, self._cur_meta = ep_dir, meta
        for key, var in self._meta_readonly_vars.items():
            var.set(str(meta.get(key, '-')))
        self._task_var.set(meta.get('task', ''))
        self._lang_var.set(meta.get('language', ''))
        self._notes_var.set(meta.get('notes', ''))
        self._save_button.config(state='normal')
        self._status_var.set('已加载 ' + meta.get('display_name', name))

        # 加载关节曲线（后台线程，避免卡 UI）
        def _load_joints():
            try:
                curves = load_curves(ep_dir, meta)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                def show_error(message=str(exc)):
                    if self._cur_meta is meta:
                        self._status_var.set(f'读取关节数据失败 · {message}')
                self.after(0, show_error)
                return

            def show_joints():
                if self._cur_meta is meta:
                    self._curves = curves
                    self._signal.config(values=list(curves), state='readonly')
                    self._signal.current(0)
                    self._plot.set_data(curves[self._signal.get()])

            self.after(0, show_joints)

        threading.Thread(target=_load_joints, daemon=True).start()

        # 加载视频
        try:
            self._video_preview.load_episode(ep_dir, meta.get('cameras'))
        except (OSError, ValueError) as error:
            self._video_preview.load_episode(None)
            self._status_var.set(f'读取相机列表失败: {error}')

    def _save_meta(self):
        if self._cur_ep_dir is None or self._cur_meta is None:
            return
        updates = {
            'task': self._task_var.get().strip(),
            'language': self._lang_var.get().strip(),
            'notes': self._notes_var.get().strip(),
        }
        try:
            if self._cur_meta != load_meta(self._cur_ep_dir):
                raise ValueError('录制信息已在外部变更，请重新选择后再编辑')
            save_meta(self._cur_ep_dir, {**self._cur_meta, **updates})
            self._cur_meta.update(updates)
            self._status_var.set('[OK] 已保存')
        except Exception as e:
            messagebox.showerror('保存失败', str(e))

    def _delete_selected(self):
        sel = self._listbox.curselection()
        if not sel:
            messagebox.showinfo('提示', '请先选择一个 episode')
            return
        name = self._episodes[sel[0]]
        if not messagebox.askyesno('确认删除', f'删除 {name}？\n此操作不可恢复。'):
            return
        ep_dir = os.path.join(self._dataset_dir, name)
        try:
            if (self._cur_ep_dir != ep_dir or self._cur_meta is None
                    or self._cur_meta != load_meta(ep_dir)):
                raise ValueError('录制已变化或未载入，请刷新并核对后再删除')
            self._video_preview.load_episode(None)
            shutil.rmtree(ep_dir)
            self._refresh_list()
            self._status_var.set(f'已删除 {name}')
        except Exception as e:
            messagebox.showerror('删除失败', str(e))

    def _export_selected(self):
        sel = self._listbox.curselection()
        if not sel:
            messagebox.showinfo('提示', '请先选择一个 episode')
            return
        names = [self._episodes[i] for i in sel]
        self._do_export(names)

    def _export_all(self):
        if not self._episodes:
            messagebox.showinfo('提示', '没有可导出的 episode')
            return
        self._do_export(self._episodes)

    def _do_export(self, names: List[str]):
        if not names:
            return
        dest = filedialog.asksaveasfilename(
            title='导出为 zip',
            defaultextension='.zip',
            filetypes=[('ZIP 文件', '*.zip')],
            initialfile=f'dataset_{len(names)}episodes'
        )
        if not dest:
            return

        def _run():
            self._status_var.set(f'导出中... ({len(names)} 条)')
            try:
                export_zip(self._dataset_dir, names, dest)
                self.after(0, lambda: self._status_var.set(f'[OK] 已导出 {len(names)} 条 -> {dest}'))
            except Exception as e:
                self.after(0, lambda message=str(e): messagebox.showerror('导出失败', message))

        threading.Thread(target=_run, daemon=True).start()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="管理 RAW 录制")
    parser.add_argument("--raw")
    app = DatasetViewer(parser.parse_args().raw)
    app.mainloop()
