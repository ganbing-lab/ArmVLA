"""Analyze one RAW source at a time, retaining only summaries and compact traces."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import av
import numpy as np

from train.convert.raw import decode
from train.viewer.data import Clip, LOAD_ERRORS, load, local, prepare_source, read, require
from train.viewer.media import inspect_videos

RATES = (10, 20, 30)
OUTCOMES = ("success", "failure", "unknown")


def read_labels(path, raw):
    if path is None:
        return {}
    doc = read(Path(path))
    require(isinstance(doc, dict) and doc.get("raw") == str(raw), "标注文件与 RAW 目录不匹配")
    records = doc.get("episodes")
    require(isinstance(records, dict) and all(isinstance(r, dict) and r.get("outcome") in OUTCOMES
                                            for r in records.values()), "标注格式不正确")
    return records


def describe(series, source):
    state = np.asarray(series["state"], dtype=float)
    target = np.asarray(series["action"], dtype=float)
    times = np.asarray(series["time"])
    positions = np.linspace(0., times[-1], 32)
    traces = np.array([np.interp(positions, times, column) for column in state.T])
    feedback_lag = 1000 * (np.asarray(series["feedback"]) - series["command"])
    low, high = state.min(axis=0), state.max(axis=0)
    metrics = dict(min_rad=low, max_rad=high, span_rad=high-low,
                   target_min_rad=target.min(axis=0), target_max_rad=target.max(axis=0),
                   travel_rad=np.abs(np.diff(state, axis=0)).sum(axis=0),
                   tracking_mae_rad=np.abs(state-target).mean(axis=0),
                   max_step_rad=np.abs(np.diff(state, axis=0)).max(axis=0))
    if source == "servo":
        for key, label in (("velocity", "velocity_rad_s"), ("current", "current_ma"), ("load", "load_pct")):
            metrics["peak_abs_" + label] = np.abs(np.asarray(series[key])).max(axis=0)
    joints = []
    for i, name in enumerate(series["names"]):
        joints.append(dict(name=name, trace_rad=traces[i].round(6).tolist(),
                           **{k: float(v[i]) for k, v in metrics.items()}))
    return dict(joints=joints, feedback_lag_p95_ms=float(np.percentile(feedback_lag, 95)),
                duration_s=float(times[-1]), samples=len(times), streams=series["streams"],
                shape=series["shape"])


def inspect_source(raw, name, label, full_video):
    clip = Clip(name)
    item = dict(source=name, task="", status="invalid", outcome="unknown", annotated=False,
                errors=[], warnings=[], estimates={}, nearest=None)
    try:
        populate = prepare_source(raw, None, clip)
        populate(clip, 0, {})
        videos = inspect_videos([clip])
        try:
            if full_video and not clip.errors:
                for camera in clip.series["cameras"]:
                    path, _ = clip.media["raw", camera]
                    w, h = clip.series["shape"][camera]
                    frames = sum(1 for _ in decode(path, (h, w, 3)))
                    require(frames == clip.series["streams"][camera]["count"], f"{camera} 解码帧数不符")
        finally:
            for video in videos.values():
                if not isinstance(video, str):
                    video.close()
        if not clip.errors:
            meta = read(local(raw / name, "meta.json"))
            kind = meta.get("telemetry_source", "servo")
            item.update(describe(clip.series, kind))
            item.update(telemetry_source=kind, config_sha256=meta["config_sha256"], outcome=clip.outcome,
                        estimates={str(k): v for k, v in clip.estimates.items()})
            if label is not None:
                if label.get("task") == clip.task and label.get("recording_id") == meta.get("recording_id"):
                    item.update(outcome=label["outcome"], annotated=True)
                else:
                    item["warnings"].append("标注指令或录制标识不符，已忽略人工标注")
            item["status"] = "test" if clip.test_only else "candidate"
            if not any(j["span_rad"] > 1e-6 for j in item["joints"]):
                item["warnings"].append("全部关节位置恒定，建议核对示教")
            if kind == "servo" and all(not np.any(clip.series[k]) for k in ("velocity", "current", "load")):
                item["warnings"].append("三组实测遥测全零，请检查回读")
    except (*LOAD_ERRORS, csv.Error, av.FFmpegError) as exc:
        clip.errors.append(str(exc) or type(exc).__name__)
    item.update(task=clip.task, errors=list(dict.fromkeys(clip.errors)))
    if item["errors"]:
        item["status"] = "invalid"
    return item


def find_neighbours(items, threshold):
    """RMS distance over normalized time. Compare like tasks in the same cohort only."""
    groups = defaultdict(list)
    for item in items:
        if item["status"] != "invalid":
            key = (item["status"], item["task"], item["config_sha256"], tuple(j["name"] for j in item["joints"]),
                   tuple(sorted((k, tuple(v)) for k, v in item["shape"].items())))
            groups[key].append(item)
    for group in groups.values():
        if len(group) == 1:
            continue
        paths = np.asarray([[j["trace_rad"] for j in row["joints"]] for row in group]).reshape(len(group), -1)
        for i, item in enumerate(group):
            # A single vector against the cohort avoids an N x N distance matrix.
            distances = np.sqrt(np.mean(np.square(paths - paths[i]), axis=1))
            distances[i] = np.inf
            best = int(np.argmin(distances))
            item["nearest"] = dict(source=group[best]["source"], rms_rad=float(distances[best]))
            if distances[best] <= threshold:
                item["warnings"].append("关节轨迹近似，请复核是否重复")


def summary(items):
    counts = Counter(item["outcome"] for item in items)
    known = counts["success"] + counts["failure"]
    rates = {}
    for rate in map(str, RATES):
        selected = [row["estimates"][rate] for row in items]
        rates[rate] = {k: sum(e[k] for e in selected) for k in ("frames", "segments")}
        rates[rate]["empty"] = sum(e["frames"] == 0 for e in selected)
    return dict(sources=len(items), seconds=sum(row["duration_s"] for row in items),
                outcomes={k: counts[k] for k in OUTCOMES}, known=known,
                success_rate=counts["success"] / known if known else None, rates=rates)


def coverage(items):
    """Compare ranges only when the complete configuration snapshot agrees."""
    groups = defaultdict(list)
    for row in items:
        groups[row["config_sha256"]].append(row)
    result = []
    for sha, rows in sorted(groups.items()):
        joints = []
        for values in zip(*(r["joints"] for r in rows), strict=True):
            joints.append(dict(name=values[0]["name"],
                               min_rad=min(j["min_rad"] for j in values),
                               max_rad=max(j["max_rad"] for j in values),
                               travel_rad=sum(j["travel_rad"] for j in values),
                               moving=sum(j["span_rad"] > 1e-6 for j in values)))
        result.append(dict(config_sha256=sha, sources=len(rows), joints=joints))
    return result


def summarize(items):
    tasks = defaultdict(list)
    for row in items:
        tasks[row["task"]].append(row)
    return dict(**summary(items), coverage=coverage(items), tasks=[dict(task=key, **summary(rows)) for key, rows in sorted(tasks.items())])


def paired_check(raw, dataset, names):
    clips = load(raw, dataset)
    videos = inspect_videos(clips)
    try:
        return dict(segments=len(clips), sources=len({c.source for c in clips}),
                    frames=sum(len(c.series.get("time", [])) for c in clips),
                    unmapped=sorted(set(names) - {c.source for c in clips}),
                    issues=[dict(source=c.source, segment=c.segment, errors=c.errors) for c in clips if c.errors])
    finally:
        for video in videos.values():
            if not isinstance(video, str):
                video.close()


def analyze(raw, *, labels=None, dataset=None, full_video=False, similar_rad=.02):
    raw = Path(raw).resolve(strict=True)
    require(raw.is_dir(), "需要 RAW 根目录")
    require(math.isfinite(similar_rad) and similar_rad >= 0, "相似阈值必须是有限非负数")
    records = read_labels(labels, raw)
    names = sorted(p.name for p in raw.glob("episode_*") if p.is_dir())
    require(names, "没有找到 episode_* 录制目录")
    items = [inspect_source(raw, name, records.get(name), full_video) for name in names]
    find_neighbours(items, similar_rad)
    report = dict(version=1, name=raw.name, full_video=full_video, similar_rad=similar_rad, items=items,
                  orphan_labels=sorted(set(records) - set(names)), total=len(items),
                  invalid=sum(row["status"] == "invalid" for row in items),
                  candidate=summarize([r for r in items if r["status"] == "candidate"]),
                  test=summarize([r for r in items if r["status"] == "test"]))
    if dataset is not None:
        try:
            report["paired"] = paired_check(raw, dataset, names)
        except (*LOAD_ERRORS, csv.Error, av.FFmpegError) as exc:
            report["paired"] = dict(error=str(exc) or type(exc).__name__)
    json.dumps(report, allow_nan=False)
    return report
