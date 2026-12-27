"""Entry point for the viewer's isolated conversion subprocess."""
import json
from pathlib import Path
import sys

from train.convert.to_lerobot import convert
from train.convert.validate import validate


def report(stage, message="", done=0, total=0):
    print("ORCA " + json.dumps(dict(stage=stage, message=message, done=done, total=total)), flush=True)


def main():
    job = json.load(sys.stdin)
    raw, dataset = Path(job["raw"]), Path(job["dataset"])
    if job["action"] == "convert":
        report("预检", f"核对 {len(job['sources'])} 条 RAW 轨迹 · {job['fps']} Hz")
        convert(raw, dataset, job["sources"], job["fps"],
                progress=lambda source, n, total: report("转换", f"{source} 已写入", n, total))
    report("验证", "通过 LeRobot 官方接口回读全部样本")
    result = validate(raw, dataset, progress=lambda n, total: report("验证", "", n, total))
    report("验证", f"通过 · {result['episodes']} 个片段 · {result['frames']} 帧 · {result['fps']} Hz"
           " · 统计量与动作窗口一致", result["frames"], result["frames"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
