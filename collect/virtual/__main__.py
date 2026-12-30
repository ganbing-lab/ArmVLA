"""Run with the capture interpreter. The optional worker uses separate training dependencies."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from collect.services.diagnostics import save_json
from .capture import capture

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "train/.venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(output, seconds=3, train_python=TRAIN):
    output = Path(output).absolute()
    if os.path.lexists(output):
        raise FileExistsError(output)
    if type(seconds) is not int or not 2 <= seconds <= 30:
        raise ValueError("duration must be 2–30 whole seconds")
    if train_python is not None:
        train_python = Path(train_python).absolute()
        if not train_python.is_file():
            raise FileNotFoundError("未找到训练环境。指定 --train-python 或使用 --capture-only")
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "raw"
    results = [capture(raw, seconds)]
    for scenario in ("servo_status", "camera_gap"):
        results.append(capture(output / "faults" / scenario, seconds, scenario))
    report = {"capture": results, "conversion": None}
    if train_python is not None:
        cache = output / "cache"
        cache.mkdir()
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   HF_DATASETS_OFFLINE="1", HF_HOME=str(cache / "hf"), TORCH_HOME=str(cache / "torch"),
                   OMP_NUM_THREADS="2", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                   TEMP=str(cache), TMP=str(cache), TMPDIR=str(cache))
        subprocess.run([str(train_python), "-B", "-m", "train.virtual_check", str(output)],
                       cwd=ROOT, env=env, check=True, timeout=600)
        report["conversion"] = json.loads((output / "validation.json").read_text(encoding="utf8"))
    save_json(output, "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new folder outside production data")
    parser.add_argument("--seconds", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture-only", action="store_true")
    mode.add_argument("--train-python", type=Path, default=TRAIN)
    args = parser.parse_args()
    try:
        result = run(args.output, args.seconds, None if args.capture_only else args.train_python)
    except (OSError, ValueError, RuntimeError, AssertionError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
