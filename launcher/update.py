"""Embedded updater and local launcher, using only the Python standard library."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.request import Request, urlopen
from zipfile import ZipFile

REPO = "ganbing-lab/ArmVLA"
HEAD = f"https://api.github.com/repos/{REPO}/commits/master"
ARCHIVE = f"https://codeload.github.com/{REPO}/zip/"
CONFIG = "collect/config.yaml"
VIEWER = "train/viewer/.venv"
REQUIREMENTS = "train/viewer/requirements.txt"
STATE = ".symarm.json"
CORE = {".python-version", "pyproject.toml", "uv.lock"}
REQUIRED = CORE | {CONFIG, REQUIREMENTS, "collect/ui/workbench.py", "train/viewer/__main__.py"}
ROOT_FILES = CORE | {"README.md", "SymArm.cmd", "Upload.cmd"}
MAX_ARCHIVE = 32 * 1024 * 1024
PYTHON = "Scripts/python.exe"


def status(percent, title, detail=""):
    print(f"@{percent}|{title}|{detail}", flush=True)


def get(url, limit, timeout, accept="application/zip"):
    request = Request(url, headers={"User-Agent": "SymArm-Launcher", "Accept": accept})
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200 or not response.url.startswith("https://"):
            raise ValueError("GitHub 返回了无效响应")
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("GitHub 响应过大")
    return data


def commit_id(data):
    sha = data.decode("ascii").strip()
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("GitHub 版本号无效")
    return sha


def latest():
    return commit_id(get(HEAD, 64, 6, "application/vnd.github.sha"))


def safe_name(name):
    for part in name.split("/"):
        if (not part or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                or re.search(r'[<>:"\\|?*\x00-\x1f]', part)):
            raise ValueError(f"不安全的文件名 {name!r}")


def managed(name):
    safe_name(name)
    parts = name.split("/")
    return name in ROOT_FILES or (len(parts) > 1 and parts[0] in {"collect", "train", "docs"}
                                 and not any(p.startswith(".") or p.lower() in
                                             {"__pycache__", "dataset", "output"} for p in parts))


def unpack(data, sha, dest, branch=False):
    prefix = "ArmVLA-master/" if branch else f"ArmVLA-{sha}/"
    files = {}
    seen = set()
    with ZipFile(BytesIO(data)) as archive:
        if commit_id(archive.comment) != sha:
            raise ValueError("下载包提交号不匹配")
        entries = archive.infolist()
        if len(entries) > 5000 or sum(e.file_size for e in entries) > 4 * MAX_ARCHIVE:
            raise ValueError("解压内容过大")
        for entry in entries:
            if (entry.orig_filename != entry.filename or not entry.filename.startswith(prefix)
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("下载包与指定的 GitHub 提交不符或包含链接")
            name = entry.filename[len(prefix):]
            if entry.is_dir() or not managed(name):
                continue
            if name.casefold() in seen or (name.casefold() == CONFIG and name != CONFIG):
                raise ValueError(f"下载包中存在重名文件 {name}")
            seen.add(name.casefold())
            contents = archive.read(entry)
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
            files[name] = sha256(contents).hexdigest()
    if not REQUIRED <= files.keys():
        raise ValueError("下载包缺少工作台或依赖文件")
    return files


def target(app, name):
    if name not in (STATE, ".venv", VIEWER) and not managed(name):
        raise ValueError(f"不是程序文件 {name}")
    path = app / name
    if path.resolve() != path.absolute():
        raise ValueError(f"安装路径包含链接 {path}")
    return path


class Changes:
    """Only exchange managed files. A journal also covers an interrupted rollback."""

    def __init__(self, home):
        self.app = home / "app"
        self.pending = home / "pending"
        self.new = self.pending / "new"
        self.old = self.pending / "old"
        self.plan = self.pending / "plan.json"
        self.app.mkdir(exist_ok=True)
        if self.pending.resolve() != self.pending.absolute():
            raise ValueError("临时安装目录不能是链接")
        self.recover()

    def recover(self):
        if self.plan.exists():
            status(40, "正在恢复上次安装", "保留本地配置和录制数据")
            for name, existed in reversed(json.loads(self.plan.read_text(encoding="utf8"))):
                path = target(self.app, name)
                backup, staged = self.old / name, self.new / name
                if existed and not backup.exists():
                    continue  # Not yet exchanged, or already restored.
                if path.exists() and not staged.exists():
                    path.replace(staged)
                if existed:
                    backup.replace(path)
            self.plan.unlink()
        if self.pending.exists():
            shutil.rmtree(self.pending, ignore_errors=True)

    def apply(self, names, verify):
        plan = [(name, target(self.app, name).exists()) for name in names]
        tmp = self.plan.with_suffix(".tmp")
        tmp.write_text(json.dumps(plan), encoding="utf8")
        tmp.replace(self.plan)
        try:
            for name, existed in plan:
                path = self.app / name
                backup, staged = self.old / name, self.new / name
                if existed:
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(backup)
                if staged.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    staged.replace(path)
            verify()
            self.plan.unlink()  # Commit only after testing at the final paths.
        except BaseException:
            self.recover()
            raise
        shutil.rmtree(self.pending, ignore_errors=True)


def run(cwd, *args):
    print(">", *args, flush=True)
    subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, check=True, timeout=900)


def probe(app):
    run(app, app / ".venv" / PYTHON, "-B", "-c",
        "import cv2,numpy,serial,yaml,PIL,paramiko; from collect.ui.workbench import Workbench; "
        "w=Workbench(); w.withdraw(); w.update_idletasks(); w.destroy()")


def probe_viewer(app):
    run(app, app / VIEWER / PYTHON, "-B", "-c", "import av,numpy,pyarrow,PIL,train.viewer.__main__")


class WorkbenchLaunch:
    def __init__(self, home, app):
        self.home = home
        self.app = app
        self.uv = home / "tools/uv.exe"
        self.warning = ""

    def cancelled(self):
        if (self.home / "cancel").exists():
            raise SystemExit(0)

    def runtime(self, version):
        # uv's unversioned patch aliases on Windows are absolute junctions. Use the
        # actual interpreter beside this EXE, even if a copy still exists elsewhere.
        matches = {}
        for path in (self.home / "python").glob("cpython-*-windows-x86_64-none"):
            release = path.name.removeprefix("cpython-").removesuffix("-windows-x86_64-none")
            if not re.fullmatch(r"3\.\d+\.\d+", release) or version not in (release, release.rsplit(".", 1)[0]):
                continue
            exe = path / "python.exe"
            if exe.resolve() == exe and exe.is_file():
                matches[int(release.split(".")[-1])] = exe
        return matches[max(matches)] if matches else None

    def relocate(self, folder):
        # uv's Windows launcher may embed an absolute path as well as pyvenv.cfg.
        # Leave developer environments and their activation scripts alone.
        env = self.app / folder
        cfg = env / "pyvenv.cfg"
        if not cfg.is_file() or cfg.resolve() != cfg:
            return
        lines = cfg.read_text(encoding="utf8", errors="replace").splitlines()
        settings = dict(line.split(" = ", 1) for line in lines if " = " in line)
        old = Path(settings.get("home", ""))
        match = re.fullmatch(r"cpython-(3\.\d+(?:\.\d+)?)-windows-x86_64-none", old.name)
        if (not match or "uv" not in settings or old.parent.parts[-2:] != (".symarm", "python")
                or old.parent == self.home / "python"):
            return
        runtime = self.runtime(match[1])
        if not runtime:
            raise FileNotFoundError(f"未找到随目录移动的 Python {match[1]}，请检查 {self.home / 'python'}")
        for path in (env / "Scripts", env / "Lib/site-packages"):
            if path.resolve() != path:
                raise ValueError(f"虚拟环境路径包含链接 {path}")
        self.cancelled()
        status(41, "正在适配新目录", str(env))
        run(self.home, self.uv, "--no-config", "--no-progress", "venv", "--offline", "--no-project",
            "--allow-existing", "--relocatable", "--python", runtime, env)

    def relocate_environments(self):
        self.relocate(".venv")
        try:
            self.relocate(VIEWER)
        except (OSError, ValueError, subprocess.SubprocessError):
            traceback.print_exc(file=sys.stdout)
            self.warning = "查看器路径更新失败，请检查运行目录"

    def start(self, check):
        self.cancelled()
        status(97, "正在打开工作台" if not check else "正在检查工作台",
               self.warning or f"已就绪  ·  {self.version}")
        if check:
            probe(self.app)
            probe_viewer(self.app)
            return int(bool(self.warning))
        if self.warning:
            time.sleep(2)
            self.cancelled()
        with subprocess.Popen([self.app / ".venv" / PYTHON, "-B", "-m", "collect.ui.workbench"],
                              cwd=self.app, stdin=subprocess.DEVNULL) as panel:
            status(100, "工作台已启动", self.version)
            return panel.wait()


class LocalProject(WorkbenchLaunch):
    """Only manage dependencies. Never apply the GitHub installer's file transactions here."""

    def __init__(self, home):
        super().__init__(home, home.parent)
        self.version = str(self.app)

    def uv_run(self, *args):
        self.cancelled()
        run(self.app, self.uv, "--no-config", "--no-progress", *args)

    def dependencies(self, folder, version, requirements, repair):
        env = target(self.app, folder)
        python = env / PYTHON
        if not env.exists():
            self.uv_run("python", "install", "--no-bin", "--no-registry", version)
            self.uv_run("venv", "--relocatable", "--managed-python", "--python", self.runtime(version) or version, env)
        elif not (env / "pyvenv.cfg").is_file() or not python.is_file():
            raise ValueError(f"已有目录不是可用的虚拟环境，请检查 {env}")
        # Install only the pinned packages. Never clear a developer's venv or remove extra packages.
        flags = ["--reinstall"] if repair else []
        if folder == ".venv":
            flags.append("--require-hashes")
        self.uv_run("pip", "install", "--no-build", "--python", python, *flags, "-r", requirements)

    def prepare(self, offline, repair=False):
        status(36, "正在检查本地项目", self.version)
        missing = sorted(name for name in REQUIRED if not (self.app / name).is_file())
        if missing:
            raise ValueError("本地项目缺少文件 " + ", ".join(missing))
        self.relocate_environments()
        if offline:
            if not (self.app / ".venv" / PYTHON).is_file():
                raise RuntimeError("本地工作台环境尚未安装，请先联网启动")
            return
        version = project_python(self.app)
        status(52, "正在检查本地工作台环境", self.version)
        with tempfile.TemporaryDirectory(dir=self.home) as folder:
            lock = Path(folder) / "requirements.txt"
            self.uv_run("export", "--locked", "--offline", "--no-dev", "--no-emit-project",
                        "--extra", "upload", "--quiet", "--output-file", lock)
            self.dependencies(".venv", version, lock, repair)
        status(69, "正在检查本地数据集查看器", self.version)
        try:
            self.dependencies(VIEWER, "3.13.9", self.app / REQUIREMENTS, repair)
        except (OSError, ValueError, subprocess.SubprocessError):
            traceback.print_exc(file=sys.stdout)
            self.warning = "查看器环境未就绪，请查看日志"


def project_python(app):
    version = (app / ".python-version").read_text(encoding="utf8").strip()
    if not re.fullmatch(r"3\.\d+(?:\.\d+)?", version):
        raise ValueError("项目 Python 版本格式不正确")
    return version


class Installer(WorkbenchLaunch):
    @property
    def version(self):
        return self.revision[:8]

    def __init__(self, home):
        self.tx = Changes(home)
        super().__init__(home, self.tx.app)
        self.new = self.tx.new
        self.state = self.app / STATE
        self.current = {}
        if self.state.exists():
            try:
                saved = json.loads(self.state.read_text(encoding="utf8"))
                if (isinstance(saved, dict) and isinstance(saved.get("files"), dict)
                        and isinstance(saved.get("sha"), str) and re.fullmatch("[a-f0-9]{40}", saved["sha"])
                        and all(managed(name) for name in saved["files"])):
                    self.current = saved
            except ValueError:
                print("安装记录损坏，准备重新安装")
        self.files = self.current.get("files", {})
        self.revision = self.current.get("sha", "")

    def uv_run(self, *args):
        self.cancelled()
        run(self.new, self.uv, "--no-config", "--no-progress", *args)

    def environment(self, name, version):
        python = self.runtime(version) or version
        self.uv_run("venv", "--relocatable", "--managed-python", "--python", python, name)
        if name == VIEWER:
            self.uv_run("pip", "install", "--no-build", "--python", f"{VIEWER}/{PYTHON}",
                        "-r", REQUIREMENTS)
        else:
            self.uv_run("sync", "--managed-python", "--python", python, "--locked",
                        "--extra", "upload", "--no-build", "--no-install-project")

    def intact(self):
        if not self.revision or not REQUIRED <= self.files.keys():
            return False
        for name, digest in self.files.items():
            path = target(self.app, name)
            if not path.is_file() or (name != CONFIG and sha256(path.read_bytes()).hexdigest() != digest):
                return False
        return (self.app / ".venv" / PYTHON).is_file()

    def needs_viewer(self):
        return (not (self.app / VIEWER / PYTHON).is_file()
                or self.current.get("viewer") != self.files.get(REQUIREMENTS))

    def install(self, sha, repair, branch_zip=None):
        status(43, "正在下载工作台", f"GitHub  ·  master  /  {sha[:8]}")
        self.tx.pending.mkdir()
        self.new.mkdir()
        data = branch_zip if branch_zip is not None else get(ARCHIVE + sha, MAX_ARCHIVE, 45)
        files = unpack(data, sha, self.new, branch_zip is not None)
        names = sorted(name for name in self.files.keys() | files.keys()
                       if repair or self.files.get(name) != files.get(name))
        # This file is the user's once installed, even if GitHub changes the default.
        if CONFIG in names and (self.app / CONFIG).exists():
            names.remove(CONFIG)
        for name in names:
            path = target(self.app, name)
            if path.is_dir() or (self.current and name not in self.files and path.exists()):
                raise FileExistsError(f"本地已有同名文件或文件夹 {path}")
        if repair or CORE.intersection(names):
            version = project_python(self.new)
            status(52, "正在安装工作台依赖", f"Python {version}  ·  采集、控制和服务器上传")
            if version != "3.11":
                self.uv_run("python", "install", "--no-bin", "--no-registry", version)
            self.environment(".venv", version)
            names.append(".venv")
        viewer = self.current.get("viewer")
        if repair or self.needs_viewer() or viewer != files[REQUIREMENTS]:
            status(69, "正在安装数据集查看器", "Python 3.13  ·  视频回放与标注")
            try:
                self.uv_run("python", "install", "--no-bin", "--no-registry", "3.13.9")
                self.environment(VIEWER, "3.13.9")
                probe_viewer(self.new)
            except (OSError, subprocess.SubprocessError):
                traceback.print_exc(file=sys.stdout)
                self.warning = "查看器安装失败，下次联网启动时会重试"
                viewer = None
            else:
                names.append(VIEWER)
                viewer = files[REQUIREMENTS]
        state = dict(sha=sha, files=files, viewer=viewer)
        (self.new / STATE).write_text(json.dumps(state), encoding="utf8")
        self.cancelled()
        status(88, "正在验证安装", "检查工作台窗口和虚拟环境")
        self.tx.apply([*names, STATE], lambda: probe(self.app))
        self.revision = sha

    def prepare(self, offline, repair=False):
        healthy = self.intact()
        if healthy and (offline or not repair):
            self.relocate_environments()
        if offline:
            if not healthy:
                raise RuntimeError("本地版本不完整，请联网安装")
            return
        try:
            status(36, "正在检查更新", "ganbing-lab / ArmVLA  ·  master")
            branch_zip = None
            try:
                sha = latest()
            except OSError:
                if healthy:
                    raise
                # Shared networks may exhaust GitHub's anonymous API quota.
                self.cancelled()
                status(40, "正在从 GitHub 下载", "首次安装  ·  master")
                branch_zip = get(ARCHIVE + "refs/heads/master", MAX_ARCHIVE, 45)
                with ZipFile(BytesIO(branch_zip)) as archive:
                    sha = commit_id(archive.comment)
            self.cancelled()
            if repair or sha != self.revision or not healthy or self.needs_viewer():
                self.install(sha, repair or not healthy, branch_zip)
        except Exception:
            if self.tx.plan.exists() or not healthy:
                raise
            traceback.print_exc(file=sys.stdout)
            self.warning = "更新未完成，已使用本地版本"
        finally:
            if self.tx.pending.exists() and not self.tx.plan.exists():
                shutil.rmtree(self.tx.pending, ignore_errors=True)


def main():
    home = Path.cwd().resolve()
    installer = LocalProject(home) if "--source" in sys.argv else Installer(home)
    installer.prepare("--offline" in sys.argv, "--repair" in sys.argv)
    return installer.start("--check" in sys.argv)


if __name__ == "__main__":
    sys.exit(main())
