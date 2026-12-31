"""SymArm desktop entry point. Keep device and optional ML dependencies in their own processes."""
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import webbrowser

from collect.config import load_config, resolve_dataset_dir

ROOT = Path(__file__).resolve().parents[2]
PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"
VIEWER = ROOT / "train/viewer/.venv" / PYTHON
TRAIN = ROOT / "train/.venv" / PYTHON
DEVICES = {"执行臂滑块": "servo_slider_test", "操控臂监视器": "controller_arm_monitor", "示教采集": "app"}
TASKS = {**{name: name for name in DEVICES}, "virtual": "虚拟测试", "editor": "RAW 管理",
         "viewer": "数据集 WebUI", "plan": "正式划分",
         "test": "测试计划", "stats": "训练统计", "score": "离线评估"}
PAGES = {
    "机械臂控制": "手动调节执行臂，或查看操控臂的关节反馈。连接前请核对串口。",
    "示教采集": "预览相机、实时模仿并录制 RAW 示教。请在采集窗口中停止录制并断开设备。",
    "虚拟硬件测试": "模拟正常采集、舵机异常与相机丢帧。全程不连接真实设备。",
    "数据集": "打开 WebUI 回放、标注、分析和转换数据。编辑原始录制或导出 ZIP 时使用桌面工具。",
    "模型训练": "训练准备 · 先按来源划分数据，再计算训练集统计量。当前版本尚未接入权重训练。",
    "模型评估": "离线比较保持、趋势基线与可选的模型预测。评估不会驱动机械臂。",
}
DOCS = ["hardware", "hardware", "virtual_hardware", "dataset_viewer", "training", "policy_evaluation"]
INK, TEAL, PAPER = "#142b40", "#087b72", "#f4f7fa"


def has_recordings(raw):
    return raw.is_dir() and any(p.is_dir() for p in raw.glob("episode_*"))


def virtual_run(raw):
    return (raw.name.lower() == "raw" and raw.parent.name.startswith("virtual-")
            and (raw.parent / "report.json").is_file())


def command(action, values, output):
    """Build an argument vector without shell interpolation."""
    def path(key):
        value = values[key].strip()
        if not value:
            raise ValueError("请先填写输入路径")
        return str(ROOT / value)

    if action in DEVICES:
        return [sys.executable, "-m", "collect.ui." + DEVICES[action]]
    if action == "editor":
        return [sys.executable, "-m", "collect.ui.dataset_viewer", "--raw", path("raw")]
    if action == "virtual":
        mode = ["--capture-only"] if values["capture"] else ["--train-python", str(TRAIN)]
        return [sys.executable, "-m", "collect.virtual", "--seconds", values["seconds"], *mode,
                "--output", str(output)]
    if action == "viewer":
        raw = Path(path("raw"))
        args = ["--labels", path("labels")] if values["labels"].strip() else []
        if virtual_run(raw):
            if not args:
                args.extend(["--labels", str(raw.parent / "labels.json")])
            args.extend(["--exports", str(raw.parent / "exports")])
        return [str(VIEWER), "-m", "train.viewer", "--raw", str(raw), "--auto",
                "--port", "0", "--no-open", "--managed", *args]
    python = str(VIEWER if VIEWER.is_file() else TRAIN)
    base = [python, "-m"]
    if action in ("plan", "test"):
        args = ["train.evaluation", "plan", "--dataset", path("dataset"), "--horizon", values["horizon"]]
        args.extend(["--test-only"] if action == "test" else ["--fraction", values["fraction"]])
    elif action in ("stats", "score"):
        args = ["train.evaluation.training"] if action == "stats" else [
            "train.evaluation", "score", "--baseline", "hold", "--baseline", "trend"]
        args.extend(["--dataset", path("dataset"), "--plan", path("plan")])
        if action == "score" and values["predictions"].strip():
            args.extend(["--predictions", path("predictions")])
    else:
        raise ValueError(action)
    return [*base, *args, "--output", str(output)]


@dataclass
class Job:
    process: subprocess.Popen
    action: str
    output: Path
    values: dict


def collect_output(process, slot, events):
    with process.stdout as stream:
        for line in stream:
            events.put((slot, line.rstrip()))
    events.put((slot, process.wait()))


class Workbench(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SymArm 灵臂共生  |  工作台")
        self.geometry("1000x720")
        self.minsize(870, 660)
        self.configure(bg=PAPER)
        self.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.jobs = {}
        self.events = Queue()
        self.url = None
        self.closing = False
        self.result = None
        try:
            raw = resolve_dataset_dir(load_config())
            warning = ""
        except Exception as exc:
            raw, warning = "", f"请检查 collect/config.yaml · {exc}"
        self.default_raw = raw
        defaults = dict(raw=raw, labels="", dataset="", plan="", predictions="",
                        seconds="3", fraction="0.2", horizon="16")
        self.fields = {k: tk.StringVar(value=v) for k, v in defaults.items()}
        self.fields.update(capture=tk.BooleanVar(value=not TRAIN.is_file()))
        nav = tk.Frame(self, bg=INK, width=205)
        nav.pack(side="left", fill="y")
        nav.pack_propagate(False)
        tk.Label(nav, text="SymArm", bg=INK, fg="white", font=("Segoe UI", 23, "bold")).pack(
            anchor="w", padx=22, pady=(24, 0))
        tk.Label(nav, text="灵臂共生    /    工作台", bg=INK, fg="#9adbd4").pack(
            anchor="w", padx=22, pady=(0, 24))
        self.tabs = {}
        for i, name in enumerate(PAGES, 1):
            button = tk.Button(nav, text=f"{i:02}    {name}", anchor="w", padx=20, pady=10,
                               fg="white", relief="flat", bd=0, cursor="hand2",
                               activebackground=TEAL, activeforeground="white",
                               command=lambda n=name: self.show(n))
            button.pack(fill="x", padx=10, pady=2)
            self.tabs[name] = button
        body = tk.Frame(self, bg=PAPER)
        body.pack(fill="both", expand=True, padx=24, pady=20)
        self.heading = tk.Label(body, bg=PAPER, fg=INK, font=("Microsoft YaHei UI", 19, "bold"))
        self.heading.pack(anchor="w")
        self.description = tk.Label(body, bg=PAPER, fg="#41596c", wraplength=590, justify="left")
        self.description.pack(anchor="w", pady=(4, 16))
        self.form = tk.Frame(body, bg="white", padx=16, pady=12)
        self.form.pack(fill="x")
        self.form.columnconfigure(1, weight=1)
        tools = tk.Frame(body, bg=PAPER)
        tools.pack(fill="x", pady=(16, 6))
        self.status = tk.Label(tools, bg=PAPER, fg=TEAL)
        self.status.pack(side="left")
        for label, callback in [("使用说明", self.help), ("最近结果", self.open_result),
                                ("停止查看器", self.stop_viewer)]:
            ttk.Button(tools, text=label, command=callback).pack(side="right", padx=2)
        self.log = scrolledtext.ScrolledText(body, height=6, bg=INK, fg="#e0eff5", relief="flat",
                                            padx=12, pady=8, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        self.show(next(iter(PAGES)))
        self.write(warning or "就绪 · 选择左侧功能开始。")
        self.refresh()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(100, self.poll)

    def show(self, name):
        self.heading.config(text=name)
        self.description.config(text=PAGES[name])
        for key, button in self.tabs.items():
            button.config(bg=TEAL if key == name else INK)
        for child in self.form.winfo_children():
            child.destroy()
        self.row = 0
        if name == "机械臂控制":
            self.actions(("执行臂滑块", "执行臂滑块"), ("操控臂监视器", "操控臂监视器"))
        elif name == "示教采集":
            self.actions(("打开示教采集", "示教采集"))
        elif name == "虚拟硬件测试":
            self.field("时长（2–30 秒）", "seconds")
            self.check("仅测试采集与故障场景，跳过转换验证", "capture")
            self.actions(("开始测试", "virtual"))
        elif name == "数据集":
            self.raw_fields()
            self.actions(("打开数据集 WebUI", "viewer"), ("编辑与导出 RAW", "editor"))
        else:
            self.field("LeRobot 目录", "dataset", "dir")
            self.field("预测步数", "horizon")
            if name == "模型训练":
                self.field("留出比例", "fraction")
                self.actions(("创建正式划分", "plan"))
            else:
                self.actions(("仅用测试录制创建计划", "test"))
            self.field("计划 plan.json", "plan", "file")
            if name == "模型训练":
                self.actions(("计算训练集统计量", "stats"))
            else:
                self.field("预测（可选）", "predictions", "file")
                self.actions(("开始离线评估", "score"))

    def raw_fields(self):
        self.field("RAW 目录", "raw", "dir")
        bar = tk.Frame(self.form, bg="white")
        bar.grid(row=self.row, column=1, columnspan=2, sticky="w", padx=8)
        ttk.Button(bar, text="最近虚拟录制", command=self.latest_virtual).pack(side="left")
        ttk.Button(bar, text="采集目录", command=lambda: self.select_raw(self.default_raw)).pack(
            side="left", padx=8)
        self.row += 1
        self.field("标注（可选）", "labels", "file")

    def select_raw(self, raw):
        if not raw:
            self.write("请检查 collect/config.yaml 的录制路径。")
            return
        self.fields["raw"].set(str(raw))
        self.fields["labels"].set("")
        self.write(f"已选择 RAW · {raw}")
        if "查看器" in self.jobs:
            self.write("更换输入后请先停止查看器，再重新打开。")

    def virtual_finished(self, job):
        self.write("虚拟测试通过 · 舵机异常与相机中断均为预期故障。"
                   + ("本次仅验证采集。" if job.values["capture"] else "已验证转换。"))
        current = self.fields["raw"].get()
        try:
            if (current and current == self.default_raw and not self.fields["labels"].get()
                    and "查看器" not in self.jobs
                    and not has_recordings(ROOT / current) and has_recordings(job.output / "raw")):
                self.select_raw(job.output / "raw")
                return
        except OSError as exc:
            self.write(f"检查录制路径失败 · {exc}")
        self.write("在数据集页中点「最近虚拟录制」可切换到本次测试。")

    def latest_virtual(self):
        # report.json is written only after every requested check succeeds.
        try:
            reports = (ROOT / "output").glob("virtual-*/report.json")
            for report in sorted(reports, key=lambda p: p.stat().st_mtime_ns, reverse=True):
                raw = report.parent / "raw"
                if report.is_file() and has_recordings(raw):
                    self.select_raw(raw)
                    return
        except OSError as exc:
            self.write(f"无法读取虚拟录制 · {exc}")
            return
        self.write("没有可用的虚拟录制，请先运行虚拟硬件测试。")

    def field(self, label, key, kind=None):
        tk.Label(self.form, text=label, bg="white", fg=INK).grid(row=self.row, column=0, sticky="w")
        ttk.Entry(self.form, textvariable=self.fields[key]).grid(row=self.row, column=1, sticky="ew", padx=8, pady=6)
        if kind:
            def browse():
                value = filedialog.askdirectory() if kind == "dir" else filedialog.askopenfilename()
                if value:
                    if key == "raw":
                        self.select_raw(value)
                    else:
                        self.fields[key].set(value)
            ttk.Button(self.form, text="浏览…", command=browse).grid(row=self.row, column=2)
        self.row += 1

    def check(self, label, key):
        tk.Checkbutton(self.form, text=label, variable=self.fields[key], bg="white").grid(
            row=self.row, column=0, columnspan=3, sticky="w")
        self.row += 1

    def actions(self, *items):
        bar = tk.Frame(self.form, bg="white")
        bar.grid(row=self.row, column=0, columnspan=3, sticky="w", pady=8)
        for label, action in items:
            tk.Button(bar, text=label, command=lambda a=action: self.start(a), bg=TEAL, fg="white",
                      activebackground=INK, activeforeground="white", cursor="hand2", relief="flat",
                      padx=16, pady=6).pack(side="left", padx=(0, 8))
        self.row += 1

    def write(self, text):
        self.log.config(state="normal")
        self.log.insert("end", text + "\n")
        self.log.delete("1.0", "end-501lines")
        self.log.see("end")
        self.log.config(state="disabled")

    def help(self):
        doc = dict(zip(PAGES, DOCS))[self.heading["text"]]
        self.open_path(ROOT / "docs" / (doc + ".md"))

    def open_path(self, path):
        try:
            if os.name == "nt":
                os.startfile(path)
            else:
                webbrowser.open(path.as_uri())
        except OSError as exc:
            self.write(f"{path} · {exc}")

    def open_result(self):
        if self.result:
            self.open_path(self.result)
        else:
            self.write("尚无已完成的离线任务。")

    def refresh(self):
        running = " · ".join(TASKS[job.action] for job in self.jobs.values())
        self.status.config(text=running or "就绪", wraplength=290, justify="left")

    def start(self, action):
        if self.closing:
            return
        values = {k: v.get() for k, v in self.fields.items()}
        viewer = action == "viewer"
        if action in DEVICES:
            slot = "设备"
        elif viewer:
            slot = "查看器"
        elif action == "editor":
            slot = "编辑"
        else:
            slot = "离线"
        # Editing or deleting recordings requires exclusive access to RAW data.
        active = {job.action for job in self.jobs.values()}
        readers = {"viewer", "示教采集"}
        if ((action == "editor" and active & readers)
                or (action in readers and "editor" in active)):
            self.write("编辑 RAW 前请先关闭采集和数据集 WebUI。编辑完成后请关闭编辑窗口。")
            return
        if slot in self.jobs:
            job = self.jobs[slot]
            if (viewer and self.url and not job.process.stdin.closed
                    and all(job.values[k] == values[k] for k in ("raw", "labels"))):
                self.open_viewer()
            else:
                self.write(f"{TASKS[job.action]} 正在运行，请先结束该任务。")
            return
        output = ROOT / "output" / (action + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        try:
            args = command(action, values, output)
            if not Path(args[0]).is_file():
                raise FileNotFoundError("缺少查看器环境，请按 docs/dataset_viewer.md 安装 train/viewer/.venv。")
            if action == "virtual" and not values["capture"] and not TRAIN.is_file():
                raise FileNotFoundError("请选择仅测试采集，或按 docs/training.md 安装 train/.venv。")
            if viewer or action == "editor":
                raw = ROOT / values["raw"].strip()
                if not has_recordings(raw):
                    problem = "没有找到 episode_* 录制" if raw.is_dir() else "RAW 目录不存在或不可用"
                    self.write(f"{problem} · {raw}\n请选择「最近虚拟录制」，或浏览包含 episode_* 的 RAW 目录。")
                    return
            process = subprocess.Popen(
                args, cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"),
                stdin=subprocess.PIPE if viewer else subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, ValueError) as exc:
            self.write(f"无法启动 · {exc}")
            return
        self.jobs[slot] = Job(process, action, output, values)
        self.refresh()
        self.write(f"已启动 · {TASKS[action]}")
        Thread(target=collect_output, args=(process, slot, self.events), daemon=True).start()

    def open_viewer(self):
        url = self.url
        self.write(url)
        try:
            if not webbrowser.open_new_tab(url):
                self.write("请复制上方地址到浏览器。")
        except (OSError, webbrowser.Error) as exc:
            self.write(f"请手动打开上方地址 · {exc}")

    def stop_viewer(self):
        if "查看器" in self.jobs:
            self.jobs["查看器"].process.stdin.close()
            self.write("正在关闭查看器，等待已提交的任务结束。")

    def poll(self):
        for _ in range(100):
            try:
                slot, event = self.events.get_nowait()
            except Empty:
                break
            job = self.jobs[slot]
            process, action, output = job.process, job.action, job.output
            if isinstance(event, str):
                if slot == "查看器" and re.fullmatch(r"http://127\.0\.0\.1:\d+/", event):
                    self.url = event
                    if not process.stdin.closed:
                        self.open_viewer()
                else:
                    self.write(event)
                continue
            del self.jobs[slot]
            if slot == "查看器":
                process.stdin.close()
                self.url = None
            if event:
                self.write(f"{TASKS[action]} 失败 · 退出码 {event}")
            elif slot == "离线":
                self.result = output
                self.write(f"完成 · {self.result}")
                if action == "virtual":
                    self.virtual_finished(job)
                if action in ("test", "plan") and all(
                        job.values[k] == self.fields[k].get() for k in ("dataset", "plan")):
                    self.fields["plan"].set(str(output / "plan.json"))
            else:
                self.write(f"已关闭 · {TASKS[action]}")
            self.refresh()
        if self.closing and not self.jobs:
            self.destroy()
        else:
            self.after(100, self.poll)

    def close(self):
        if self.jobs.keys() - {"查看器"}:
            messagebox.showinfo("任务运行中", "请先关闭设备或编辑窗口，并等待离线任务完成。", parent=self)
        elif self.jobs:
            self.closing = True
            self.stop_viewer()
        else:
            self.destroy()


if __name__ == "__main__":
    Workbench().mainloop()
