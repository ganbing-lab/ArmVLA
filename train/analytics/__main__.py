"""Build a local, self-contained report. The input recordings stay read-only."""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

from train.convert.publish import publish
from .metrics import analyze

HERE = Path(__file__).parent


def spreadsheet_text(value):
    text = str(value)
    if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n")):
        return "'" + text
    return text


def write_report(root, report):
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (root / "summary.json").write_text(encoded, encoding="utf8")
    template = (HERE / "report.html").read_text(encoding="utf8")
    script = (HERE / "report.js").read_text(encoding="utf8")
    html = template.replace("/*SCRIPT*/", script).replace("/*REPORT*/", encoded.replace("<", "\\u003c"))
    (root / "index.html").write_text(html, encoding="utf8")
    with (root / "episodes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        base = ["source", "task", "status", "outcome", "annotated", "samples", "duration_s", "feedback_lag_p95_ms"]
        writer.writerow([*base, *(f"{k}_{hz}hz" for hz in (10, 20, 30) for k in ("frames", "segments")),
                         "nearest", "rms_rad", "warnings", "errors"])
        for row in report["items"]:
            near = row["nearest"] or {}
            writer.writerow([*(spreadsheet_text(row.get(k, "")) for k in base),
                             *(row["estimates"].get(str(hz), {}).get(k, "") for hz in (10, 20, 30)
                               for k in ("frames", "segments")),
                             spreadsheet_text(near.get("source", "")), near.get("rms_rad", ""),
                             spreadsheet_text(" / ".join(row["warnings"])), spreadsheet_text(" / ".join(row["errors"]))])


def build(raw, output, **options):
    output = Path(output).absolute()
    if os.path.lexists(output):
        raise FileExistsError(output)
    for path in (raw, options.get("dataset")):
        if path is not None and output.resolve().is_relative_to(Path(path).resolve()):
            raise ValueError("分析报告必须放在输入数据目录之外")
    report = analyze(raw, **options)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "report"
        root.mkdir()
        write_report(root, report)
        publish(root, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="viewer annotations for this RAW root")
    parser.add_argument("--dataset", type=Path, help="optional matching LeRobot export")
    parser.add_argument("--full-video", action="store_true", help="decode every RAW frame")
    parser.add_argument("--similar-rad", type=float, default=.02, help="flag similar motion below this RMS")
    args = parser.parse_args()
    try:
        report = build(**vars(args))
    except (ValueError, TypeError, LookupError, OSError, ArithmeticError) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")
    paired = report.get("paired")
    if paired and "error" in paired:
        print(f"LeRobot 对照失败 · {paired['error']}")
    elif paired:
        print(f"LeRobot 对照 · {len(paired['issues'])} 段异常 · {len(paired['unmapped'])} 条 RAW 未导出")
    print(f"{args.output / 'index.html'} · 候选 {report['candidate']['sources']} · "
          f"测试 {report['test']['sources']} · 异常 {report['invalid']}")


if __name__ == "__main__":
    main()
