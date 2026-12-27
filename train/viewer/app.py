"""直接运行此文件，用查看器的独立环境浏览本工作树的 RAW 轨迹。"""
import os
from pathlib import Path
import subprocess
import sys


def main(args):
    viewer = Path(__file__).resolve().parent
    python = viewer / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise SystemExit(f"未找到查看器环境 {python}，请按 docs/dataset_viewer.md 安装。")

    command = [str(python), "-m", "train.viewer", "--auto", "--raw", "dataset/raw", *args]
    try:
        return subprocess.run(command, cwd=viewer.parents[1]).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
