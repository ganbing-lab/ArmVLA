"""Entry point for the viewer's isolated conversion subprocess."""
import json
from pathlib import Path
from time import perf_counter
import sys

from train.convert.to_lerobot import convert
from train.convert.validate import validate
from . import PROGRESS_PREFIX
from .data import load, require


def report(stage, message="", done=0, total=0, mode=""):
    print(PROGRESS_PREFIX + json.dumps(dict(stage=stage, message=message, done=done, total=total, mode=mode)), flush=True)


def main():
    job = json.load(sys.stdin)
    raw, dataset = Path(job["raw"]), Path(job["dataset"])
    if job["action"] == "convert":
        fields = job["telemetry"]
        report("预检", f"核对 {len(job['sources'])} 条 RAW 轨迹 · {job['fps']} Hz"
               f" · {7*(1+len(fields))} 维观测 · {', '.join(fields) or '仅位置'}", mode="CPU · 完整性检查")
        times = {}
        start = perf_counter()
        result = convert(raw, dataset, job["sources"], job["fps"], telemetry=fields, on_timing=times.update,
                on_mode=lambda mode: report("转换", mode, mode=mode),
                progress=lambda source, n, total: report("转换", f"{source} 已写入" if source else "", n, total))
        if any(row["test_only"] for row in result["episodes"]):
            report("快检", "包含仅用于测试流程的条目，正式训练时请排除")
        report("快检", f"预检至导出 {perf_counter()-start:.1f} 秒 · 各相机累计解码 {times['decode']:.1f} 秒"
               f" · 统计 {times['stats']:.1f} 秒 · 编码 {times['encode']:.1f} 秒 · 视频抽检 {times['check']:.1f} 秒"
               f" · 写表与回读 {times['write']:.1f} 秒", mode="CPU · 表格与源轨迹核对")
        start = perf_counter()
        clips = load(raw, dataset)
        require(len(clips) == len(result["episodes"]), "片段数不符")
        for clip in clips:
            require(clip.series and not clip.errors, f"{clip.source} · {' · '.join(clip.errors)}")
        report("快检", f"通过 · 快检 · {len(clips)} 段 · {result['total_frames']} 帧 · 视频抽检"
               f" · 表格与源轨迹核对 {perf_counter()-start:.1f} 秒")
        return
    report("完整验证", "通过 LeRobot 官方接口回读全部样本", mode="CPU · 批量回读")
    result = validate(raw, dataset, progress=lambda n, total: report("完整验证", "", n, total))
    report("完整验证", f"通过 · 完整验证 · {result['episodes']} 个片段 · {result['frames']} 帧 · {result['fps']} Hz"
           f" · {result['observation_dim']} 维观测 · 统计量与动作窗口一致", result["frames"], result["frames"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
