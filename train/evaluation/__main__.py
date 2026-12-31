"""Reproducible offline comparison on local, validated SymArm LeRobot v3 exports."""
import argparse
from pathlib import Path

import av

from .data import prepare
from .metrics import score
from .policies import BASELINES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="freeze source split and write current observations")
    compare = commands.add_parser("score", help="score ordered JSONL forecasts and/or simple baselines")
    for command in (plan, compare):
        command.add_argument("--dataset", required=True, type=Path, help="validated local v3.0 dataset")
        command.add_argument("--output", required=True, type=Path, help="new output directory")
    selection = plan.add_mutually_exclusive_group()
    selection.add_argument("--test-only", action="store_true", help="workflow checks on test recordings only")
    selection.add_argument("--holdout", action="append", metavar="SOURCE", help="explicit RAW source, repeatable")
    selection.add_argument("--fraction", type=float, help="automatic holdout fraction (default 0.2)")
    plan.add_argument("--seed", type=int, default=0, help="deterministic source split seed")
    plan.add_argument("--task", dest="tasks", action="append", help="exact instruction, repeatable")
    plan.add_argument("--horizon", type=int, default=16, help="forecast length, default 16")
    compare.add_argument("--plan", required=True, type=Path, dest="plan_path", help="plan.json from plan")
    compare.add_argument("--predictions", type=Path, action="append", default=[], help="JSONL stream, repeatable")
    compare.add_argument("--baseline", dest="baselines", choices=BASELINES, action="append", default=[])
    compare.add_argument("--budget-ms", type=float, help="latency budget (default one frame period)")
    args = vars(parser.parse_args())
    command, root = args.pop("command"), args["output"]
    try:
        if command == "plan":
            result = prepare(**args)
            print(f"{root / 'plan.json'} · {result['mode']} · 训练 {len(result['training_sources'])} 条 · "
                  f"评估 {len(result['evaluation_sources'])} 条 / {result['evaluation_frames']} 帧")
        else:
            result = score(**args)
            print(f"{root / 'report.md'} · {result['plan']['mode']}")
            for m in result["models"]:
                print(f"{m['policy']['name']} · 首步 MAE {m['steps'][0]['mae_rad']:.6f} rad · "
                      f"全窗口 MAE {m['overall']['mae_rad']:.6f} rad · 有效动作 {m['overall']['actions']}")
    except (OSError, LookupError, TypeError, AttributeError, ArithmeticError, ValueError, av.FFmpegError) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
