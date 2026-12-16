"""采集端和转换端共用的时间戳读取与最近邻匹配。"""

import bisect
import csv
import math
import json
import os
from itertools import chain
from typing import List, Optional, Sequence, Tuple

DEFAULT_TOLERANCE = 0.05  # 秒，约 1.5 个 30Hz 帧周期


def load_frame_timestamps(path: str, *, strict=False) -> List[float]:
    """读取 *_frames.csv，返回按帧顺序的相对时间戳（秒）

    兼容只有一列时间戳的文件。
    """
    timestamps: List[float] = []
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = (row for row in csv.reader(f) if row)
        first = next(reader, None)
        if first is None:
            return timestamps
        columns = len(first)
        header = [value.strip() for value in first]
        if strict and first != ['frame_index', 'timestamp']:
            raise ValueError(f'{path}: 非法帧表头')
        rows = reader
        if header not in (['timestamp'], ['frame_index', 'timestamp']):
            rows = chain((first,), reader)
        for index, row in enumerate(rows):
            if len(row) != columns or columns not in (1, 2):
                raise ValueError(f'{path}: 第 {index + 1} 条帧记录列数错误')
            if columns == 2:
                try:
                    frame_index = int(row[0])
                except ValueError as error:
                    raise ValueError(f'{path}: 非法帧序号 {row[0]!r}') from error
                if frame_index != index:
                    raise ValueError(f'{path}: 预期帧序号 {index}，实际为 {frame_index}')
            stamp = float(row[-1])
            if strict and (stamp < 0 or (timestamps and stamp <= timestamps[-1])):
                raise ValueError(f'{path}: 非法帧时间戳')
            timestamps.append(stamp)
    _ensure_sorted(timestamps, path)
    return timestamps


DEFAULT_NAMES = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper']


def joint_names(config):
    names = config.get('executor_servos', {}).get('joint_names', DEFAULT_NAMES)
    if (not isinstance(names, list) or len(names) != 7 or
            not all(isinstance(n, str) and n.strip() and n != 'timestamp' for n in names)
            or len(set(names)) != 7):
        raise ValueError("需要七个不重复的关节列名")
    return names


def _executor_bounds(config):
    if 'servo_calibration' not in config:
        return [(-math.tau, math.tau)] * 7
    bounds = []
    for sid in config['executor_servos']['ids']:
        cal = config['servo_calibration'][str(sid)]
        scale = cal['range_rad'] / cal['range_enc'] * (-1 if cal.get('reverse') else 1)
        bounds.append(sorted((enc - cal['zero_pos']) * scale
                             for enc in (cal.get('min_enc', 0), cal.get('max_enc', 4095))))
    if len(bounds) != 7:
        raise ValueError('标定数量错误')
    return bounds


def load_joint_table(ep_dir: str) -> Tuple[List[float], List[List[float]]]:
    """读取 joints.csv，返回 (时间戳列表, 关节列表)"""
    path = os.path.join(ep_dir, 'joints.csv')
    timestamps: List[float] = []
    joints: List[List[float]] = []
    with open(path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        snapshot = os.path.join(ep_dir, 'config.json')
        config = {}
        if os.path.exists(snapshot):
            with open(snapshot, encoding='utf8') as source:
                config = json.load(source)
        names = joint_names(config)
        if next(reader, None) != ['timestamp', *names]:
            raise ValueError(f'{path}: 非法关节表头')
        step = config.get('recording', {}).get('max_step_rad', 0.8)
        bounds = _executor_bounds(config)
        for row in reader:
            if not row:
                continue
            if len(row) != 8:
                raise ValueError(f'{path}:{reader.line_num} 关节列数错误')
            ts, *values = map(float, row)
            if ts < 0 or (timestamps and ts <= timestamps[-1]):
                raise ValueError(f'{path}:{reader.line_num} 关节时间戳错误')
            for i, (value, (lo, hi)) in enumerate(zip(values, bounds)):
                if not lo - 1e-6 <= value <= hi + 1e-6:
                    raise ValueError(f'{path}:{reader.line_num} {names[i]} 非有限或越界')
                if joints and abs(value - joints[-1][i]) > step:
                    raise ValueError(f'{path}:{reader.line_num} {names[i]} 异常跳变')
            timestamps.append(ts)
            joints.append(values)
    _ensure_sorted(timestamps, path)
    return timestamps, joints


def _ensure_sorted(values: Sequence[float], path: str) -> None:
    """最近邻匹配依赖有限且升序的时间戳。"""
    prev = -math.inf
    for cur in values:
        if not math.isfinite(cur):
            raise ValueError(f'{path}: 时间戳必须为有限数（{cur}）')
        if cur < prev:
            raise ValueError(f'{path}: 时间戳不是升序（{prev} -> {cur}）')
        prev = cur


def nearest_index(query: float, ref: Sequence[float]) -> int:
    """ref 中距离 query 最近的索引（ref 必须升序且非空）"""
    if not ref or not math.isfinite(query):
        raise ValueError('最近邻匹配需要有限的查询时间戳和非空参照序列')
    pos = bisect.bisect_left(ref, query)
    if pos == 0:
        return 0
    if pos >= len(ref):
        return len(ref) - 1
    before, after = ref[pos - 1], ref[pos]
    return pos - 1 if (query - before) <= (after - query) else pos


def nearest_indices(
    query_ts: Sequence[float],
    ref_ts: Sequence[float],
    tolerance: Optional[float] = DEFAULT_TOLERANCE,
) -> List[Optional[int]]:
    """把 query 时间戳逐个匹配到 ref 上，返回索引列表

    tolerance=None 表示不限容差；非有限或超出容差的 query 返回 None。
    ref_ts 为空时全部返回 None（调用方应据此丢弃整个 episode）。
    """
    if tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError('匹配容差必须为有限非负数或 None')
    if not ref_ts:
        return [None] * len(query_ts)
    _ensure_sorted(ref_ts, '参照时间戳')

    result: List[Optional[int]] = []
    for ts in query_ts:
        if not math.isfinite(ts):
            result.append(None)
            continue
        idx = nearest_index(ts, ref_ts)
        if tolerance is not None and abs(ref_ts[idx] - ts) > tolerance:
            result.append(None)
        else:
            result.append(idx)
    return result


def coverage(
    query_ts: Sequence[float],
    ref_ts: Sequence[float],
    tolerance: Optional[float] = DEFAULT_TOLERANCE,
) -> Tuple[int, int, float]:
    """返回 (匹配上的数量, 总数, 匹配率)，用于导入时做数据质量检查"""
    matches = nearest_indices(query_ts, ref_ts, tolerance)
    hit = sum(1 for m in matches if m is not None)
    total = len(matches)
    return hit, total, (hit / total if total else 0.0)


def load_commands(ep_dir, joint_ts):
    """Validate the one-to-one cycle log and return command times and targets."""
    with open(os.path.join(ep_dir, 'config.json'), encoding='utf8') as source:
        config = json.load(source)
    prefix = ['timestamp', 'command_timestamp', *['command_' + n for n in joint_names(config)],
              'controller_timestamp']
    ids = config.get('controller_servos', {}).get('ids')
    bounds = _executor_bounds(config)
    step = config.get('recording', {}).get('max_step_rad', 0.8)
    times, targets = [], []
    with open(os.path.join(ep_dir, 'motion.csv'), encoding='utf8', newline='') as source:
        reader = csv.reader(source)
        header = next(reader, [])
        suffix = [f'controller_{i}' for i in ids] if ids else header[len(prefix):]
        if not suffix or header != prefix + suffix:
            raise ValueError('motion.csv 表头错误')
        for index, row in enumerate(reader):
            values = list(map(float, row))
            if len(values) != len(header) or not all(map(math.isfinite, values)):
                raise ValueError('motion.csv 列数或数值错误')
            stamp, command = values[:2]
            if (index >= len(joint_ts) or stamp != joint_ts[index]
                    or not 0 <= values[9] <= command <= stamp
                    or (index and values[9] < joint_ts[index - 1])):
                raise ValueError('motion.csv 与关节采样周期不一致')
            for i, (lo, hi) in enumerate(bounds):
                value = values[2 + i]
                if not lo - 1e-6 <= value <= hi + 1e-6:
                    raise ValueError(f'motion.csv:{reader.line_num} 指令越界')
                if targets and abs(value - targets[-1][i]) > step:
                    raise ValueError(f'motion.csv:{reader.line_num} 指令异常跳变')
            times.append(command)
            targets.append(values[2:9])
    if len(times) != len(joint_ts):
        raise ValueError('motion.csv 样本缺失')
    return times, targets


def training_indices(joint_ts, commands, cameras, fps):
    """Shared acceptance/conversion grid. Never extrapolate beyond a stream."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('训练帧率必须为正有限数')
    if not joint_ts or not commands or not cameras or not all(cameras.values()):
        return
    start = max(joint_ts[0], *(t[0] for t in cameras.values()))
    end = min(commands[-1] - 1 / fps, *(t[-1] for t in cameras.values()))
    for i in range(int((end - start) * fps) + 1):
        t = start + i / fps
        if t > end:
            break
        state = nearest_index(t, joint_ts)
        action = nearest_index(t + 1 / fps, commands)
        frames = {name: nearest_index(t, times) for name, times in cameras.items()}
        if (commands[action] <= joint_ts[state]
                or abs(commands[action] - t - 1 / fps) > 0.5 / fps
                or abs(joint_ts[state] - t) > 0.5 / fps
                or any(abs(cameras[k][v] - t) > 0.5 / fps for k, v in frames.items())):
            continue
        yield t, state, action, frames
