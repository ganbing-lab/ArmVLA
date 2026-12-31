"""Fit vector statistics and open only the training frames of a frozen evaluation split."""
import numpy as np

from train.observations import ACTION
from train.viewer.data import require
from .data import Dataset
from .policies import load_plan


def vector_stats(data, plan):
    """Merge segment moments in float64. Never use export-wide metadata statistics."""
    data.verify(plan)
    count = 0
    mean, m2 = {}, {}
    for i in plan["training_episodes"]:
        arrays = data.read(i)
        size = len(arrays[ACTION])
        for key, values in arrays.items():
            values = values.astype(np.float64)
            center = values.mean(axis=0)
            moment = np.square(values-center).sum(axis=0)
            if count:
                delta = center - mean[key]
                mean[key] += delta * (size / (count+size))
                m2[key] += moment + np.square(delta) * (count * size / (count+size))
            else:
                mean[key], m2[key] = center, moment
        count += size
    require(count, "该评估计划没有可训练来源")
    return {key: dict(count=count, mean=mean[key].tolist(), std=np.sqrt(m2[key]/count).tolist())
            for key in mean}


def open_training_split(dataset, plan_path):
    """Return a LeRobotDataset with forward windows, plus train-only vector stats for pack_observation."""
    data = Dataset(dataset)
    plan = load_plan(plan_path)
    stats = vector_stats(data, plan)
    # Keep the optional LeRobot stack out of lightweight planning and scoring environments.
    from lerobot.datasets import LeRobotDataset
    from train.convert.to_lerobot import REPO

    ids = plan["training_episodes"]
    deltas = [k/data.fps for k in range(plan["options"]["horizon"])]
    subset = LeRobotDataset(REPO, root=data.root, episodes=ids, delta_timestamps={ACTION: deltas},
                            video_backend="pyav", token=False)
    require(subset.episodes == ids and len(subset) == stats[ACTION]["count"], "训练子集长度或片段不符")
    return subset, stats


def main():
    """Export training-only vector statistics for the workbench."""
    import argparse
    from pathlib import Path
    from .data import destination, encode

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    with destination(args.output, args.dataset, args.plan.parent) as root:
        stats = vector_stats(Dataset(args.dataset), plan)
        result = dict(plan_id=plan["plan_id"], training_sources=plan["training_sources"], stats=stats)
        (root / "stats.json").write_text(encode(result), encoding="utf8")
    print(f"训练集 {stats[ACTION]['count']} 帧 · {args.output / 'stats.json'}")


if __name__ == "__main__":
    main()
