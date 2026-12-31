"""Build a portable, allowlisted Linux training archive using only the standard library."""
import argparse
import io
import json
from pathlib import Path
import re
import tarfile

from train.convert.mapping import read_mapping

ROOT = Path(__file__).resolve().parents[2]
CODE = [
    "docs/xvla-training.md", "train/__init__.py", "train/observations.py",
    "collect/timestamps.py", "collect/telemetry.py", "collect/camera_schema.py",
    "collect/services/__init__.py", "collect/services/session.py", "collect/services/validation.py",
    "train/viewer/__init__.py", "train/viewer/data.py",
    *("train/evaluation/" + name + ".py" for name in (
        "__init__", "__main__", "data", "metrics", "policies", "report")),
    *("train/convert/" + name + ".py" for name in (
        "__init__", "align", "codecs", "mapping", "publish", "raw", "streaming", "to_lerobot", "validate")),
    *("train/xvla/" + name for name in (
        "__init__.py", "__main__.py", "benchmark.py", "fit.py", "inputs.py", "windows.py", "requirements.txt",
        "setup.sh", "run.sh", "train.sh", "resume.sh", "evaluate.sh")),
]
ASSETS = {
    "xvla-base": ("config.json", "model.safetensors", "policy_preprocessor.json"),
    "bart-large": ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt"),
}


def add_file(archive, root, name, target):
    path = root / name
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"文件缺失或路径越界 {path}")
    info = tarfile.TarInfo("Arm-XVLA/" + target)
    info.size = path.stat().st_size
    if name.endswith(".sh"):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        info.size = len(content)
        info.mode = 0o755
        archive.addfile(info, io.BytesIO(content))
    else:
        with path.open("rb") as f:
            archive.addfile(info, f)


def dataset_files(dataset):
    yield from ("meta/info.json", "meta/tasks.parquet", "meta/stats.json")
    features = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))["features"]
    shards = {"data": "parquet", "meta/episodes": "parquet"}
    for key, value in features.items():
        if value["dtype"] == "video":
            if not re.fullmatch(r"observation\.images\.[\w-]+", key):
                raise ValueError(f"不支持的相机名 {key}")
            shards[f"videos/{key}"] = "mp4"
    for folder, ext in shards.items():
        paths = sorted((dataset / folder).glob(f"chunk-*/file-*.{ext}"))
        if not paths:
            raise ValueError(f"缺少 {folder} 分片")
        for path in paths:
            local = path.relative_to(dataset / folder).as_posix()
            if re.fullmatch(r"chunk-\d+/file-\d+\." + ext, local):
                yield f"{folder}/{local}"


def pack(output, dataset=None, assets=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        try:
            with tarfile.open(fileobj=f, mode="w") as archive:
                for name in CODE:
                    add_file(archive, ROOT, name, name)
                if dataset:
                    dataset = dataset.resolve(strict=True)
                    for name in dataset_files(dataset):
                        add_file(archive, dataset, name, "dataset/lerobot/" + name)
                    mapping = json.dumps(read_mapping(dataset), ensure_ascii=False).encode("utf-8")
                    info = tarfile.TarInfo("Arm-XVLA/dataset/lerobot/source_map.json")
                    info.size = len(mapping)
                    archive.addfile(info, io.BytesIO(mapping))
                if assets:
                    assets = assets.resolve(strict=True)
                    for folder, names in ASSETS.items():
                        for name in names:
                            add_file(archive, assets, f"{folder}/{name}", f"output/{folder}/{name}")
        except BaseException:
            f.close()
            output.unlink(missing_ok=True)
            raise
    print(f"{output.resolve()} ({output.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="选填，仅打包指定的 LeRobot 导出目录")
    parser.add_argument("--assets", type=Path, help="选填，包含 xvla-base 和 bart-large 的目录")
    parser.add_argument("--output", type=Path, default=Path("output/Arm-XVLA.tar"))
    opts = parser.parse_args()
    pack(opts.output, opts.dataset, opts.assets)
