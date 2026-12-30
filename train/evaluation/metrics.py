"""Score fixed-length predicted chunks against valid, same-episode targets only."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from train.observations import ACTION
from train.viewer.data import require
from .data import Dataset, destination, names
from .policies import action_block, baseline, check_header, load_plan, parse
from .report import markdown


def summarize(count, absolute, squared, maximum):
    if not count:
        return dict(actions=0, mae_rad=None, rmse_rad=None, peak_rad=None,
                    arm_mae_rad=None, gripper_mae_rad=None)
    return dict(actions=int(count), mae_rad=float(absolute.mean()/count),
                rmse_rad=math.sqrt(float(squared.mean()/count)), peak_rad=float(maximum.max()),
                arm_mae_rad=float(absolute[:6].mean()/count), gripper_mae_rad=float(absolute[6]/count))


class Totals:
    """Accumulate in float64, giving each valid target in a chunk equal weight."""

    def __init__(self):
        self.count = 0
        self.absolute = np.zeros(7)
        self.squared = np.zeros(7)
        self.maximum = np.zeros(7)

    def add(self, count, absolute, squared, maximum):
        self.count += count
        self.absolute += absolute
        self.squared += squared
        np.maximum(self.maximum, maximum, out=self.maximum)

    def result(self):
        return summarize(self.count, self.absolute, self.squared, self.maximum)


def latency(values, budget):
    if not values:
        return None
    data = np.asarray(values, dtype=np.float64)
    return dict(count=len(data), p50_ms=float(np.percentile(data, 50)), p95_ms=float(np.percentile(data, 95)),
                p99_ms=float(np.percentile(data, 99)), max_ms=float(data.max()), budget_ms=budget,
                over_budget=int(np.sum(data > budget)), over_budget_fraction=float(np.mean(data > budget)))


def cell(value):
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


class Scores:
    def __init__(self, info, plan):
        self.info = info
        self.horizon = plan["options"]["horizon"]
        self.count = np.zeros(self.horizon, dtype=np.int64)
        self.absolute = np.zeros((self.horizon, 7))
        self.squared = np.zeros_like(self.absolute)
        self.maximum = np.zeros_like(self.absolute)
        self.sources = defaultdict(Totals)
        self.tasks = defaultdict(Totals)
        self.durations = []
        self.worst = None
        self.has_latency = None

    def update(self, row, episode, t, reference, writer):
        i = episode["episode_index"]
        require(type(row["episode_index"]) is int and row["episode_index"] == i
                and type(row["frame_index"]) is int and row["frame_index"] == t,
                f"预测行缺失、重复或顺序错误，预期片段 {i} 帧 {t}")
        prediction = action_block(row["actions"], self.horizon)
        ms = row.get("latency_ms")
        if self.has_latency is None:
            self.has_latency = ms is not None
        require((ms is not None) == self.has_latency, "延迟须全量提供或全部省略")
        if ms is not None:
            require(type(ms) in (float, int) and math.isfinite(ms) and 0 <= ms <= np.finfo(np.float32).max,
                    "延迟必须为有限非负毫秒数")
            self.durations.append(float(ms))
        n = len(reference)
        absolute = np.abs(prediction[:n] - reference)
        squared = np.square(absolute)
        self.count[:n] += 1
        self.absolute[:n] += absolute
        self.squared[:n] += squared
        np.maximum(self.maximum[:n], absolute, out=self.maximum[:n])
        sums = (n, absolute.sum(axis=0), squared.sum(axis=0), absolute.max(axis=0))
        self.sources[episode["source"]].add(*sums)
        self.tasks[episode["task"]].add(*sums)
        first = float(absolute[0].mean())
        if self.worst is None or first > self.worst["first_mae_rad"]:
            self.worst = dict(source=episode["source"], episode_index=i, frame_index=t, first_mae_rad=first)
        writer.writerow([cell(self.info["name"]), cell(episode["source"]), i, t, n, first,
                         float(absolute.mean()), ms, *reference[0].tolist(), *prediction[0].tolist()])

    def result(self, budget):
        count = int(self.count.sum())
        absolute, squared, maximum = self.absolute.sum(axis=0), self.squared.sum(axis=0), self.maximum.max(axis=0)
        total = summarize(count, absolute, squared, maximum)
        joints = [dict(name=name, mae_rad=float(absolute[j]/count), rmse_rad=math.sqrt(squared[j]/count),
                       peak_rad=float(maximum[j])) for j, name in enumerate(self.info["joint_names"])]
        steps = [dict(offset=i, **summarize(n, self.absolute[i], self.squared[i], self.maximum[i]))
                 for i, n in enumerate(self.count)]
        sources = {k: v.result() for k, v in self.sources.items()}
        tasks = {k: v.result() for k, v in self.tasks.items()}
        return dict(policy=self.info, frames=int(self.count[0]), masked=int(self.count[0])*self.horizon-count,
                    overall=total, joints=joints, steps=steps, sources=sources, tasks=tasks,
                    source_macro_mae_rad=float(np.mean([r["mae_rad"] for r in sources.values()])),
                    latency=latency(self.durations, budget), worst_first=self.worst)


def _score(data, plan, path, writer, budget):
    checksum = sha256()
    with Path(path).open("rb") as stream:
        raw = stream.readline()
        checksum.update(raw)
        info = parse(raw.decode("utf-8-sig"))
        check_header(info, plan)
        scores = Scores(info, plan)
        for i in plan["evaluation_episodes"]:
            episode = data.records[i]
            truth = data.read(i)[ACTION]
            for t in range(len(truth)):
                line = stream.readline()
                checksum.update(line)
                require(line, f"缺少片段 {i} 第 {t} 帧预测")
                try:
                    scores.update(parse(line.decode("utf8")), episode, t, truth[t:t+scores.horizon], writer)
                except (LookupError, ValueError, TypeError, ArithmeticError) as exc:
                    raise ValueError(f"{info['name']} 片段 {i} 第 {t} 帧 · {exc}") from exc
        require(not stream.readline(), f"{info['name']} 有多余预测行")
    return dict(scores.result(budget), predictions_sha256=checksum.hexdigest())


def score(dataset, plan_path, output, *, predictions=(), baselines=(), budget_ms=None):
    """Every model must serve the same full stream. A failure cancels the entire report."""
    plan = load_plan(plan_path)
    data = Dataset(dataset)
    data.verify(plan)
    budget = 1000 / data.fps if budget_ms is None else budget_ms
    require(type(budget) in (int, float) and math.isfinite(budget) and budget > 0, "延迟预算须为正数")
    require(names(list(baselines)), "基线名称重复")
    require(predictions or baselines, "至少提供一种基线或模型预测文件")
    with destination(output, dataset, Path(plan_path).parent) as root:
        files = list(map(Path, predictions))
        for name in baselines:
            path = root / f"{name}.jsonl"
            baseline(data, plan, name, path)
            files.append(path)
        with (root / "frames.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["policy", "source", "episode_index", "frame_index", "valid_steps",
                             "first_mae_rad", "window_mae_rad", "latency_ms",
                             *(prefix + name for prefix in ("target_", "predicted_") for name in data.names)])
            models = [_score(data, plan, file, writer, budget) for file in files]
        require(names([model["policy"]["name"] for model in models]), "模型名称重复，无法区分")
        result = dict(version=1, plan=plan, budget_ms=budget, models=models)
        (root / "report.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),
                                          encoding="utf8")
        (root / "report.md").write_text(markdown(result), encoding="utf8")
    return result
