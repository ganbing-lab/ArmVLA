"""Single local conversion queue. Browser input never selects a command or an absolute path."""
from collections import deque
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from threading import Lock, Thread
from time import monotonic
from uuid import uuid4

from train.convert.mapping import MAPPING, has_dataset, legacy_mapping
from train.convert.publish import publish
from collect.telemetry import SIGNALS
from train.observations import selected_units
from . import PROGRESS_PREFIX
from .data import require

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / "train/.venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
INSTALLING = ENV / ".viewer-installing"


def needs_setup():
    return not PYTHON.is_file() or INSTALLING.exists()


def valid_name(name):
    return (isinstance(name, str) and re.fullmatch(r"[\w-]{1,64}", name)
            and not re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³]", name, re.I))


def target(root, group, name):
    require(valid_name(name) and (group == "" or valid_name(group)),
            "目录和名称限 1–64 个字母、数字、汉字、下划线或短横线，不能使用设备名")
    require(not has_dataset(root), "导出根目录已是数据集，请通过 --exports 指定新目录")
    folder = root / group
    require(folder.resolve() == folder and not has_dataset(folder),
            "不能写入链接目录或已有数据集，请另选子目录")
    path = folder / name
    require(not os.path.lexists(path), f"目录已存在，请换一个名称 · {path}")
    return path


def datasets(root):
    if not root.is_dir():
        return {}
    found = {}
    for pattern in ("*.json", "*/*.json", "*/*/*.json"):
        for file in root.glob(pattern):
            path = file.parent
            key = path.relative_to(root).as_posix()
            if key != "." and not all(valid_name(part) for part in key.split("/")):
                continue
            if file.resolve() != file or not file.is_file():
                continue
            if file.name == MAPPING or ((path / "meta/info.json").is_file() and legacy_mapping(file)):
                found[key] = path
    return found


class Jobs:
    def __init__(self, raw, root, explicit, activate, analyze):
        self.raw = raw
        self.root = root
        self.explicit = explicit
        self.activate = activate
        self.analyze = analyze
        self.lock = Lock()
        self.state = dict(status="idle", log=[])
        self.thread = None

    def choices(self):
        paths = datasets(self.root)
        if self.explicit and self.explicit not in paths.values():
            paths[f"@{self.explicit.name}"] = self.explicit
        return paths

    def snapshot(self):
        with self.lock:
            state = self.state.copy()
            if state["status"] == "running" and state["total"] and state["done"]:
                elapsed = monotonic() - self.started
                if elapsed > 0:
                    speed = state["done"] / elapsed
                    state.update(speed=speed, eta=(state["total"] - state["done"]) / speed)
            return state

    def start(self, body, sources):
        action = body["action"]
        require(action in ("convert", "open", "validate", "analysis"), "未知操作")
        params = dict(action=action, raw=str(self.raw))
        if action == "analysis":
            require(type(body.get("full", False)) is bool, "逐帧选项无效")
            path = ROOT / "output" / ("analytics-" + uuid4().hex)
            params["full"] = body.get("full", False)
        elif action == "convert":
            path = target(self.root, body.get("group", ""), body["name"])
            fps, ids = body["fps"], body["sources"]
            require(type(fps) is int and fps in (10, 20, 30), "请选择 10、20 或 30 Hz")
            require(type(ids) is list and ids and all(isinstance(i, str) for i in ids)
                    and len(set(ids)) == len(ids), "请选择源轨迹，且不能重复")
            for name in ids:
                require(name in sources and not sources[name]["errors"] and sources[name]["count"],
                        f"轨迹不存在或质检异常 · {name}")
                if body.get("successOnly"):
                    require(sources[name]["label"]["outcome"] == "success", f"成功标注已变化 · {name}")
            params.update(fps=fps, sources=ids, telemetry=list(selected_units(body.get("telemetry", SIGNALS))))
        else:
            key = body["key"]
            if key == "" and action == "open":
                path = None
            else:
                path = self.choices().get(key)
                require(path is not None, "未找到该数据集")
        setup = action in ("convert", "validate") and needs_setup()
        require(not setup or body.get("setup") is True, "请先确认安装独立转换环境")
        with self.lock:
            require(self.state["status"] != "running", "已有任务在运行")
            self.started = monotonic()
            self.state = dict(id=uuid4().hex, status="running", stage="准备", log=[], mode="",
                              action=action, path=str(path or self.raw), done=0, total=0)
            self.thread = Thread(target=self.run, args=(params, path, setup), daemon=False)
            try:
                self.thread.start()
            except RuntimeError as exc:
                self.thread = None
                self.state.update(status="failed", stage="失败", log=[str(exc)])
                raise ValueError(f"无法启动任务线程 · {exc}") from exc
            return self.state.copy()

    def update(self, stage, message="", done=0, total=0, mode=""):
        with self.lock:
            old = self.state
            if old["stage"] != stage or mode:
                now = monotonic()
                elapsed = now - self.started
                if old["total"] and old["done"] == old["total"] and elapsed > 0:
                    summary = f"{old['stage']} · {elapsed:.1f} 秒 · 平均 {old['done']/elapsed:.1f} 帧/秒"
                    old["log"] = (old["log"] + [summary])[-60:]
                self.started = now
                self.state["mode"] = mode
            self.state.update(stage=stage, done=done, total=total)
            if message:
                self.state["log"] = (self.state["log"] + [message[-1000:]])[-60:]

    def command(self, cmd, params=None):
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   PYTHONUTF8="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
        # Keep encoder diagnostics off the progress stream: native writes can interleave.
        diagnostics = deque(maxlen=12)
        with subprocess.Popen(cmd, cwd=ROOT, env=env, text=True, encoding="utf8", errors="replace",
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            def read_errors():
                for line in proc.stderr:
                    if line.strip():
                        if params:
                            diagnostics.append(line.strip())
                        elif not line.strip().startswith("+ "):
                            self.update("安装", line.strip())

            reader = Thread(target=read_errors)
            reader.start()
            try:
                if params:
                    proc.stdin.write(json.dumps(params))
                proc.stdin.close()
                for line in proc.stdout:
                    if line.startswith(PROGRESS_PREFIX):
                        self.update(**json.loads(line.removeprefix(PROGRESS_PREFIX)))
                code = proc.wait()
            except Exception:
                proc.kill()
                raise
            finally:
                reader.join()
            if code:
                detail = "\n".join(diagnostics)
                raise RuntimeError(f"{self.snapshot()['stage']}失败 · {detail or '请检查上方日志'}")

    def install(self):
        uv = shutil.which("uv")
        require(uv, "未找到 uv，请参照 docs/training.md 安装转换环境")
        self.update("安装", "正在准备独立环境 train/.venv")
        if not INSTALLING.exists():
            require(not ENV.exists(), "train/.venv 已存在但缺少解释器，请按 docs/training.md 检查环境")
            ENV.mkdir()
            INSTALLING.touch()
        if not PYTHON.is_file():
            self.command([sys.executable, "-m", "venv", "--without-pip", str(ENV)])
        platform = "windows" if os.name == "nt" else "linux"
        self.command([uv, "pip", "install", "--python", str(PYTHON), "-r",
                      f"train/requirements-{platform}.txt"])
        self.command([uv, "pip", "check", "--python", str(PYTHON)])
        INSTALLING.unlink()

    def run(self, params, path, setup):
        try:
            if setup:
                self.install()
            worker = [str(PYTHON), "-u", "-m", "train.viewer.worker"]
            if params["action"] == "convert":
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=path.parent, prefix=".building-") as tmp:
                    staged = Path(tmp) / "dataset"
                    self.update("准备", "启动独立转换进程")
                    self.command(worker, dict(params, dataset=str(staged)))
                    publish(staged, path)
                self.update("载入", f"已发布 · {path}")
            elif params["action"] == "validate":
                self.command(worker, dict(params, dataset=str(path)))
            if params["action"] == "analysis":
                self.update("分析", "正在检查 RAW 轨迹与标注")
                self.analyze(path, params["full"])
            else:
                self.update("载入", "正在载入轨迹和视频信息")
                self.activate(path)
        except Exception as exc:
            self.update("失败", f"{type(exc).__name__} · {exc}")
            status = "failed"
        else:
            self.update("完成", "已生成分析报告" if params["action"] == "analysis" else "已载入数据集")
            status = "done"
        with self.lock:
            self.state["status"] = status
