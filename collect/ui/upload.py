"""Standalone SymArm upload window. No credentials or network operations in the viewer."""
from dataclasses import fields
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from collect.upload.plan import ROOT, Cancelled, check, prepare
from collect.upload.server import AUTH, Profile, connect, load_profiles, save_profiles
from collect.upload.transfer import upload

NAVY, TEAL, BACK = "#142b40", "#087b72", "#f4f7fa"
MODES = {"scripts": "训练脚本", "dataset": "数据集"}


def size(value):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{value:.0f} B"
        value /= 1024


class UploadWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SymArm 灵臂共生  |  服务器上传")
        self.geometry("940x748")
        self.minsize(825, 685)
        self.configure(bg=BACK)
        self.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.events = Queue()
        self.cancel = Event()
        self.busy = False
        self.pending_close = False
        self.plan = None
        self.restore = []
        self.values = {f.name: tk.StringVar(value=f.default) for f in fields(Profile)}
        self.sources = {kind: tk.StringVar() for kind in MODES}
        self.names = {kind: tk.StringVar() for kind in MODES}
        self.profile_name = tk.StringVar()
        self.status = tk.StringVar(value="选择来源并预览文件。只有确认上传后才会传输文件。")
        self.summary = tk.StringVar(value="尚未生成清单")
        self.rate = tk.StringVar()
        self.build()
        try:
            self.profiles = load_profiles()
            self.picker["values"] = list(self.profiles)
            if self.profiles:
                self.profile_name.set(next(iter(self.profiles)))
                self.select_profile()
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            self.profiles = None
            self.status.set(f"无法读取服务器配置，已禁用保存 · {exc}")
        for var in (*self.values.values(), *self.sources.values(), *self.names.values()):
            var.trace_add("write", self.invalidate)
        self.tabs.bind("<<NotebookTabChanged>>", self.invalidate)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(80, self.poll)

    def build(self):
        banner = tk.Frame(self, bg=NAVY, padx=22, pady=12)
        banner.pack(fill="x")
        tk.Label(banner, text="SymArm   /   服务器上传", bg=NAVY, fg="white",
                 font=("Microsoft YaHei UI", 15, "bold")).pack(side="left")
        tk.Label(banner, text="SSH    ·    SFTP", bg=NAVY, fg="#9adbd4").pack(side="right")
        self.body = body = tk.Frame(self, bg=BACK)
        body.pack(fill="both", expand=True, padx=20, pady=(12, 0))
        panel = ttk.LabelFrame(body, text="连接设置", padding=(12, 6))
        panel.pack(fill="x", pady=(0, 10))
        panel.columnconfigure(1, weight=3)
        panel.columnconfigure(5, weight=2)
        ttk.Label(panel, text="服务器").grid(row=0, column=0)
        self.picker = ttk.Combobox(panel, textvariable=self.profile_name, width=16)
        self.picker.grid(row=0, column=1, sticky="ew", padx=8, pady=4)
        self.picker.bind("<<ComboboxSelected>>", self.select_profile)
        controls = ttk.Frame(panel)
        controls.grid(row=0, column=2, columnspan=4, sticky="ew")
        for title, cmd in [("新建", self.new_profile), ("保存配置", self.save), ("测试连接", self.test)]:
            ttk.Button(controls, text=title, command=cmd).pack(side="left", padx=4)
        ttk.Label(controls, text="密码和口令不保存", foreground=TEAL).pack(side="right")
        for label, key, col, width in [("主机", "host", 0, 20), ("端口", "port", 2, 7), ("用户", "user", 4, 14)]:
            ttk.Label(panel, text=label).grid(row=1, column=col)
            ttk.Entry(panel, textvariable=self.values[key], width=width).grid(
                row=1, column=col+1, sticky="ew", padx=8, pady=4)
        ttk.Label(panel, text="认证").grid(row=2, column=0)
        auth = ttk.Combobox(panel, textvariable=self.values["auth"], values=AUTH, state="readonly", width=16)
        auth.grid(row=2, column=1, sticky="ew", padx=8, pady=4)
        auth.bind("<<ComboboxSelected>>", self.auth_changed)
        ttk.Label(panel, text="私钥").grid(row=2, column=2)
        self.key_entry = ttk.Entry(panel, textvariable=self.values["key"])
        self.key_entry.grid(row=2, column=3, columnspan=3, sticky="ew", padx=(8, 86))
        self.key_button = ttk.Button(panel, text="选择…", width=8, command=self.choose_key)
        self.key_button.grid(row=2, column=5, sticky="e", padx=8)
        self.tabs = ttk.Notebook(body)
        self.tabs.pack(fill="x")
        for kind, title in MODES.items():
            page = ttk.Frame(self.tabs, padding=(12, 8))
            page.columnconfigure(1, weight=1)
            self.tabs.add(page, text=f"   上传{title}   ")
            ttk.Label(page, text="本地来源").grid(row=0, column=0)
            ttk.Entry(page, textvariable=self.sources[kind]).grid(row=0, column=1, sticky="ew", padx=8)
            buttons = ttk.Frame(page)
            buttons.grid(row=0, column=2, columnspan=2)
            if kind == "scripts":
                ttk.Button(buttons, text="单个脚本", command=lambda: self.choose(True)).pack(side="left")
                ttk.Button(buttons, text="本项目", command=self.project).pack(side="left", padx=4)
            ttk.Button(buttons, text="选择目录", command=self.choose).pack(side="left")
            ttk.Label(page, text="远端父目录").grid(row=1, column=0)
            ttk.Entry(page, textvariable=self.values[kind]).grid(row=1, column=1, sticky="ew", padx=8, pady=6)
            ttk.Label(page, text="目录名").grid(row=1, column=2)
            ttk.Entry(page, textvariable=self.names[kind], width=22).grid(row=1, column=3, padx=(8, 0))
            hint = ("「本项目」包含 X-VLA 训练脚本和共享模块。数据集需单独上传，模型权重不随脚本上传。"
                    if kind == "scripts" else "选择含 meta、data 和 source_map.json 的 LeRobot v3 根目录。请先在 WebUI 完成验证。")
            ttk.Label(page, text=hint, foreground="#40596d").grid(row=2, column=0, columnspan=4, sticky="w")
        tools = tk.Frame(body, bg=BACK)
        tools.pack(fill="x", pady=8)
        ttk.Button(tools, text="预览文件", command=self.preview).pack(side="left")
        tk.Label(tools, textvariable=self.summary, bg=BACK, fg=NAVY).pack(side="left", padx=10)
        self.send = tk.Button(tools, bg=TEAL, fg="white", relief="flat", padx=16, pady=4,
                              text="确认上传", state="disabled", command=self.submit)
        self.send.pack(side="right")
        listing = ttk.Frame(body)
        listing.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(listing, columns=("file", "size"), show="headings", height=5)
        self.tree.heading("file", text="上传清单  /  相对路径", anchor="w")
        self.tree.heading("size", text="大小", anchor="e")
        self.tree.column("file", width=540)
        self.tree.column("size", width=112, stretch=False, anchor="e")
        scroll = ttk.Scrollbar(listing, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        footer = tk.Frame(self, bg=BACK)
        footer.pack(fill="x", padx=20, pady=(8, 12))
        self.stop = ttk.Button(footer, text="取消", command=self.abort, state="disabled")
        self.stop.pack(side="right", padx=(10, 0))
        self.bar = ttk.Progressbar(footer, maximum=100)
        self.bar.pack(fill="x")
        tk.Label(footer, textvariable=self.rate, bg=BACK, fg=TEAL).pack(anchor="w")
        tk.Label(footer, textvariable=self.status, bg=BACK, fg=NAVY, wraplength=670,
                 justify="left", anchor="w").pack(fill="x")

    def kind(self):
        return tuple(MODES)[self.tabs.index("current")]

    def profile(self):
        return Profile(**{k: v.get().strip() for k, v in self.values.items()})

    def select_profile(self, event=None):
        profile = (self.profiles or {}).get(self.profile_name.get(), Profile())
        for key, var in self.values.items():
            var.set(getattr(profile, key))
        self.auth_changed()

    def auth_changed(self, event=None):
        state = "normal" if self.values["auth"].get() == AUTH[0] else "disabled"
        self.key_entry.configure(state=state)
        self.key_button.configure(state=state)

    def new_profile(self):
        self.profile_name.set("")
        self.select_profile()

    def save(self):
        name = self.profile_name.get().strip()
        if self.profiles is None or not name:
            self.status.set("请检查配置文件并填写服务器名称。")
            return
        try:
            profile = self.profile()
            profile.validate()
            if name in self.profiles and not messagebox.askyesno("保存配置", f"更新服务器「{name}」？", parent=self):
                return
            records = {**self.profiles, name: profile}
            save_profiles(records)
            self.profiles = records
            self.picker["values"] = list(records)
            self.status.set(f"已保存 · {name}")
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))

    def choose_key(self):
        key = filedialog.askopenfilename(parent=self, title="选择 SSH 私钥")
        if key:
            self.values["key"].set(key)

    def project(self):
        self.sources["scripts"].set(str(ROOT))
        self.names["scripts"].set("symarm")

    def choose(self, single=False):
        kind = self.kind()
        if single:
            value = filedialog.askopenfilename(parent=self, filetypes=[("训练脚本", "*.py *.sh")])
        else:
            base = ROOT / "dataset/lerobot" if kind == "dataset" else ROOT
            value = filedialog.askdirectory(parent=self, initialdir=str(base if base.exists() else ROOT))
        if value:
            self.sources[kind].set(value)
            self.names[kind].set(Path(value).stem if single else Path(value).name)

    def invalidate(self, *_):
        if self.plan:
            self.plan = None
            self.tree.delete(*self.tree.get_children())
            self.summary.set("输入已变化，请重新预览")
            self.status.set("请重新预览并确认远端路径。")
            self.send.configure(state="disabled", text="确认上传")
            self.bar["value"] = 0
            self.rate.set("")

    def secret(self, profile):
        profile.validate()
        if profile.auth == AUTH[0] and not profile.key:
            return ""
        label = "私钥口令（无口令可留空）" if profile.auth == AUTH[0] else "SSH 登录密码"
        return simpledialog.askstring("身份认证", label, show="*", parent=self)

    def test(self):
        self.network(None)

    def submit(self):
        plan = self.plan
        if not plan or self.busy:
            return
        p = self.profile()
        warning = f"\n含 {plan.test_count} 个仅供测试的片段。" if plan.test_count else ""
        if messagebox.askyesno("确认上传" + MODES[self.kind()],
                               f"{p.user}@{p.host}:{p.port}\n{plan.target}\n"
                               f"{len(plan.items)} 个文件 · {size(plan.total)}{warning}\n"
                               "请核对清单，确认不含密钥和敏感配置。继续上传？",
                               default="no", parent=self):
            self.network(plan)

    def network(self, plan):
        profile = self.profile()
        try:
            secret = self.secret(profile)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        if secret is None:
            return

        def run(progress):
            check(self.cancel)
            with connect(profile, secret, self.trust) as sftp:
                check(self.cancel)
                if not plan:
                    return f"SSH 和 SFTP 连接成功 · 主目录 {sftp.normalize('.')}"
                sent = upload(sftp, plan, self.cancel, progress)
                return f"已校验 {len(plan.items)} 个文件 · 本次发送 {size(sent)} · {plan.target}"

        self.start(run, "正在连接服务器…")

    def trust(self, host, algorithm, fingerprint):
        reply = Queue()
        self.events.put(("trust", (host, algorithm, fingerprint, reply)))
        return reply.get()

    def preview(self):
        self.invalidate()
        kind = self.kind()
        args = (kind, self.sources[kind].get(), self.values[kind].get(), self.names[kind].get(), self.cancel)
        self.start(lambda report: prepare(*args, report), "正在生成清单和 SHA-256 校验值…")

    def start(self, task, message):
        if self.busy:
            return
        self.busy = True
        self.cancel.clear()
        self.status.set(message)
        self.bar["value"] = 0
        self.rate.set("")
        self.stop.configure(state="normal")
        self.freeze(self.body)

        def worker():
            started = last = monotonic()

            def report(stage, name, done, total, sent):
                nonlocal last
                now = monotonic()
                if now - last >= 0.1:
                    self.events.put(("progress", (stage, name, done, total, sent, now - started)))
                    last = now
            try:
                result = task(report)
            except Cancelled:
                result = "已取消。重新上传相同清单可从已校验的断点继续。"
            except Exception as exc:
                hints = {"AuthenticationException": "认证失败，请检查用户名、认证方式和凭据。",
                         "BadHostKeyException": "服务器指纹与记录不符，已拒绝连接。请与管理员核对。",
                         "NoValidConnectionsError": "无法连接，请检查主机、端口和网络。"}
                result = "操作失败 · " + hints.get(type(exc).__name__, f"{type(exc).__name__} · {exc}")
            self.events.put(("done", result))

        Thread(target=worker, daemon=True).start()

    def freeze(self, parent):
        for widget in parent.winfo_children():
            if isinstance(widget, (ttk.Button, ttk.Entry, tk.Button)):
                self.restore.append((widget, widget["state"]))
                widget.configure(state="disabled")
            elif isinstance(widget, ttk.Notebook):
                for index in range(len(MODES)):
                    if index != widget.index("current"):
                        widget.tab(index, state="disabled")
            self.freeze(widget)

    def abort(self):
        self.cancel.set()
        self.status.set("正在取消，等待当前网络操作返回…")

    def finish(self, result):
        self.busy = False
        self.stop.configure(state="disabled")
        for widget, state in self.restore:
            widget.configure(state=state)
        self.restore.clear()
        for index in range(len(MODES)):
            self.tabs.tab(index, state="normal")
        if isinstance(result, str):
            self.status.set(result)
            self.rate.set("")
            if not self.cancel.is_set() and not result.startswith("操作失败"):
                self.bar["value"] = 100
        else:
            self.plan = result
            for item in result.items:
                self.tree.insert("", "end", values=(item.name, size(item.size)))
            warning = f" · 测试片段 {result.test_count}" if result.test_count else ""
            self.summary.set(f"{len(result.items)} 个文件 · {size(result.total)}{warning}")
            self.status.set("将上传至 " + result.target)
            self.bar["value"] = 100
            self.send.configure(text="确认上传" + MODES[self.kind()], state="normal")
        if self.pending_close:
            self.destroy()

    def poll(self):
        while True:
            try:
                event, data = self.events.get_nowait()
            except Empty:
                break
            if event == "trust":
                host, algorithm, fingerprint, reply = data
                reply.put(not self.cancel.is_set() and messagebox.askyesno(
                    "首次连接 · 核对主机指纹", f"{host} · {algorithm}\n{fingerprint}\n"
                    "请与服务器管理方提供的指纹核对。是否信任并保存？", default="no", parent=self))
            elif event == "progress" and not self.cancel.is_set():
                stage, name, done, total, sent, elapsed = data
                self.bar["value"] = 100 * done / max(1, total)
                eta = round(elapsed * (total - done) / done) if done else 0
                speed = f" · 平均发送 {size(sent / elapsed)}/s" if sent else ""
                remaining = f" · 预计剩余 {eta // 60} 分 {eta % 60} 秒" if eta else ""
                self.rate.set(f"{self.bar['value']:.1f}% · 总计 {size(total)}{speed}{remaining}")
                self.status.set(f"{stage} · {name}")
            elif event == "done":
                self.finish(data)
                if self.pending_close:
                    return
        self.after(80, self.poll)

    def close(self):
        if not self.busy:
            self.destroy()
        elif messagebox.askyesno("任务运行中", "取消当前操作并退出？", parent=self):
            self.pending_close = True
            self.abort()


if __name__ == "__main__":
    UploadWindow().mainloop()
