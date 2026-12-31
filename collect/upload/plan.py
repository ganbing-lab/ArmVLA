"""Build an explicit, immutable transfer list before contacting a server."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import stat

ROOT = Path(__file__).resolve().parents[2]
BLOCK = 256 * 1024
ASSETS = {"train/analytics/report.html", "train/analytics/report.js",
          "train/viewer/index.html", "train/viewer/app.js", "train/viewer/style.css"}
SHARED = {"collect/camera_schema.py", "collect/telemetry.py", "collect/timestamps.py",
          "collect/services/__init__.py", "collect/services/session.py",
          "collect/services/diagnostics.py", "collect/services/validation.py"}
SKIP = {"__pycache__", "venv", "env", "node_modules", "build", "dist", "dataset", "datasets",
        "data", "videos", "output", "outputs", "logs", "checkpoints", "wandb", "runs", "raw"}
SECRET = re.compile(r"secret|credential|password|private[_-]?key|token(?!iz)|id_rsa|id_ed25519|"
                    r"api[_-]?key|service[_-]?account", re.I)


class Cancelled(Exception):
    pass


def check(cancel):
    if cancel.is_set():
        raise Cancelled()


def remote_path(value):
    value = value.strip()
    if (not value.startswith("/") or value.startswith("//") or "\\" in value
            or ".." in value.split("/") or re.search(r"[\x00-\x1f\x7f]", value)):
        raise ValueError("请填写 Linux 绝对路径，例如 /home/ran/datasets")
    return str(PurePosixPath(value))


def component(value):
    if (not value or value.startswith(".") or value.strip() != value
            or re.search(r"[/\\\x00-\x1f\x7f]", value)):
        raise ValueError(f"文件或目录名无效 · {value!r}")
    return value


def local_stat(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"不上传链接或重解析点 · {path}")
    return info


def stamp(info):
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino


@dataclass(frozen=True)
class Item:
    name: str
    size: int
    digest: str
    identity: tuple


@dataclass(frozen=True)
class Plan:
    root: Path
    target: str
    items: tuple[Item, ...]
    test_count: int

    @property
    def total(self):
        return sum(i.size for i in self.items)

    def source(self, item):
        path = self.root
        local_stat(path)
        for part in item.name.split("/"):
            path = path / part
            info = local_stat(path)
        if stamp(info) != item.identity:
            raise ValueError(f"文件已变动，请重新预览 · {item.name}")
        return path


def script(name):
    p = PurePosixPath(name)
    if SECRET.search(name):
        return False
    return (p.suffix.lower() in {".py", ".sh", ".yaml", ".yml", ".toml", ".json", ".cfg", ".ini"}
            or p.match("requirements*.txt") or p.name in ("Dockerfile", "Makefile"))


def dataset(name):
    return (name in {"source_map.json", "meta/info.json", "meta/stats.json", "meta/tasks.parquet"}
            or re.fullmatch(r"(data|meta/episodes)/chunk-\d+/file-\d+\.parquet", name)
            or re.fullmatch(r"videos/[^/]+/chunk-\d+/file-\d+\.mp4", name))


def files(root, kind, cancel, folder=None):
    folder = folder or root
    if kind == "scripts" and (folder / "meta/info.json").is_file():
        raise ValueError("脚本来源包含 LeRobot 数据集，请单独选择代码目录")
    for path in sorted(folder.iterdir()):
        check(cancel)
        if path.name.startswith("."):
            continue
        name = path.relative_to(root).as_posix()
        if kind == "scripts":
            if path.name.lower() in SKIP or path.name.startswith("episode_"):
                continue
            if root == ROOT and not (name in ("train", "collect", "collect/services")
                                     or name.startswith("train/") or name in SHARED):
                continue
            if root == ROOT and name == "train/tests":
                continue
        elif path.parent == root and path.name not in ("data", "meta", "videos", "source_map.json"):
            continue
        info = local_stat(path)
        component(path.name)
        if stat.S_ISDIR(info.st_mode):
            yield from files(root, kind, cancel, path)
        elif stat.S_ISREG(info.st_mode):
            if kind == "scripts":
                include = script(name) or (root == ROOT and name in ASSETS)
            else:
                include = dataset(name)
            if include:
                yield path


def validate_export(root, names):
    required = {"meta/info.json", "meta/tasks.parquet", "meta/stats.json", "source_map.json"}
    if not required <= names or not all(any(n.startswith(prefix) for n in names)
                                        for prefix in ("data/", "meta/episodes/")):
        raise ValueError("请选择本项目转换的完整 LeRobot v3 目录，需要 meta、data 和 source_map.json")
    info = json.loads((root / "meta/info.json").read_text(encoding="utf8"))
    mapping = json.loads((root / "source_map.json").read_text(encoding="utf8"))
    episodes = mapping["episodes"]
    if (info["codebase_version"] != "v3.0" or not episodes or len(episodes) != info["total_episodes"]
            or mapping["total_frames"] != info["total_frames"] or mapping["fps"] != info["fps"]):
        raise ValueError("数据版本、来源映射、帧数或帧率不一致")
    for key, feature in info["features"].items():
        if feature["dtype"] == "video" and not any(n.startswith(f"videos/{key}/") for n in names):
            raise ValueError(f"缺少相机视频 · {key}")
    return sum(bool(row.get("test_only")) for row in episodes)


def prepare(kind, source, parent, name, cancel, progress):
    if kind not in ("scripts", "dataset") or not source.strip():
        raise ValueError("请先选择上传来源")
    target = str(PurePosixPath(remote_path(parent)) / component(name))
    path = Path(source).expanduser().absolute()
    info = local_stat(path)
    if stat.S_ISDIR(info.st_mode):
        root = path
        paths = list(files(root, kind, cancel))
    elif kind == "scripts" and stat.S_ISREG(info.st_mode) and script(component(path.name)):
        root, paths = path.parent, [path]
    else:
        raise ValueError("请选择脚本文件、代码目录或 LeRobot 数据集目录")
    names = {p.relative_to(root).as_posix() for p in paths}
    test_count = validate_export(root, names) if kind == "dataset" else 0
    if kind == "scripts" and not any(n.lower().endswith((".py", ".sh")) for n in names):
        raise ValueError("未找到可上传的 .py 或 .sh 脚本")
    items = []
    total = sum(local_stat(p).st_size for p in paths)
    done = 0
    for file in paths:
        check(cancel)
        relative = file.relative_to(root).as_posix()
        before = local_stat(file)
        digest = sha256()
        with file.open("rb") as stream:
            tail = b""
            while block := stream.read(BLOCK):
                check(cancel)
                if kind == "scripts" and b"PRIVATE KEY-----" in tail + block:
                    raise ValueError(f"脚本中疑似包含私钥 · {relative}")
                tail = block[-16:]
                digest.update(block)
                done += len(block)
                progress("扫描", relative, done, total, 0)
        if stamp(before) != stamp(local_stat(file)):
            raise ValueError(f"扫描期间文件已变动 · {relative}")
        items.append(Item(relative, before.st_size, digest.hexdigest(), stamp(before)))
    return Plan(root, target, tuple(items), test_count)
