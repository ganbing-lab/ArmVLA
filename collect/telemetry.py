"""Shared RAW telemetry schema. Each row belongs to exactly one encoder sample."""

import csv
import math
from pathlib import Path

from .services.session import JointTelemetry

FILENAME = "telemetry.csv"
SIGNALS = ("velocity", "current", "load")
FLOAT32_MAX = float.fromhex("0x1.fffffep127")
UNITS = dict(zip(SIGNALS, ("rad/s", "mA", "%"), strict=True))


def header(names):
    return ["timestamp", *(f"{name}_{field}" for name in names for field in JointTelemetry._fields)]


def iter_telemetry(folder, names, timestamps):
    path = Path(folder) / FILENAME
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{FILENAME} 缺失或路径无效")
    columns = header(names)
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        if next(reader, None) != columns:
            raise ValueError(f"{FILENAME} 遥测表头或关节顺序错误")
        for ts in timestamps:
            row = next(reader, [])
            try:
                if len(row) != len(columns) or float(row[0]) != ts:
                    raise ValueError
                values = list(map(float, row[1:]))
                if not all(math.isfinite(v) and abs(v) <= FLOAT32_MAX for v in values):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"{FILENAME} 第 {reader.line_num} 行遥测数据无效或与关节时间戳不一致") from exc
            yield values
        if next(reader, None) is not None:
            raise ValueError(f"{FILENAME} 遥测样本多于关节样本")


def load_telemetry(folder, meta, names, timestamps, quality=None):
    """Return signal -> cycles x joints for a complete encoder recording."""
    if (type(meta.get("test_only", False)) is not bool
            or meta.get("telemetry_source", "servo") not in ("servo", "zero_fill", "simulated")
            or (meta.get("telemetry_source") in ("zero_fill", "simulated") and not meta.get("test_only"))):
        raise ValueError("遥测来源与测试用途标识不符")
    declared = meta.get("telemetry_file")
    count = (quality or {}).get("telemetry_count")
    if declared != FILENAME or meta.get("joint_sample_source") != "encoder":
        raise ValueError(f"{FILENAME} 文件映射或数据来源错误")
    if count is not None and count != len(timestamps):
        raise ValueError(f"{FILENAME} 遥测样本数与质检报告不符")
    result = {name: [] for name in SIGNALS}
    for row in iter_telemetry(folder, names, timestamps):
        if meta.get("telemetry_source") == "zero_fill" and any(row):
            raise ValueError(f"{FILENAME} 数值与补零标识不一致")
        for index, key in enumerate(SIGNALS):
            result[key].append(row[index::len(SIGNALS)])
    return result
