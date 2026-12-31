"""A loopback-only review server. Static files, plots and annotations stay local."""
import argparse
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import urlsplit
from uuid import uuid4
import webbrowser

import av

from train.convert.mapping import has_dataset
from .jobs import Jobs, needs_setup
from .data import load, read, require
from .media import inspect_videos

STATIC = Path(__file__).parent
ASSETS = {"": ("index.html", "text/html"), "app.js": ("app.js", "text/javascript"),
          "style.css": ("style.css", "text/css")}
OUTCOMES = ("unknown", "success", "failure")


class Labels:
    def __init__(self, path, raw):
        self.path = path
        self.raw = str(raw.resolve())
        self.lock = Lock()
        self.records = {}
        self.previous = None
        if path.exists():
            saved = read(path)
            require(saved["raw"] == self.raw, "标注文件属于其他 RAW 目录，请另选 --labels")
            self.previous = saved
            self.records = saved["episodes"]
            require(all(r["outcome"] in OUTCOMES for r in self.records.values()), "标注值无效")

    def get(self, clip):
        record = self.records.get(clip.source)
        if (record and record.get("recording_id") == clip.recording_id
                and record.get("task") == clip.task):
            return record
        return {"outcome": clip.outcome, "updated": None}

    def save(self, clip, outcome, previous):
        require(outcome in OUTCOMES and clip.series, "无法标注此轨迹")
        with self.lock:
            require(previous == self.get(clip)["updated"], "标注已更改，请刷新后再试")
            record = dict(outcome=outcome, updated=datetime.now(timezone.utc).isoformat(), task=clip.task)
            if clip.recording_id is not None:
                record["recording_id"] = clip.recording_id
            updated = {**self.records, clip.source: record}
            require((read(self.path) if self.path.exists() else None) == self.previous,
                    "标注文件已在外部修改，请重启查看器")
            content = dict(raw=self.raw, episodes=updated)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, encoding="utf8",
                                             delete=False) as file:
                json.dump(content, file, ensure_ascii=False, indent=2)
            os.replace(file.name, self.path)
            self.previous = content
            self.records = updated
            return record


class Catalog:
    def __init__(self, raw, dataset=None, shared=None):
        self.instance = uuid4().hex
        self.path = dataset
        self.clips = load(raw, dataset)
        self.videos = inspect_videos(self.clips, shared)
        self.name = (dataset or raw).name

    def close(self, shared):
        for path, video in self.videos.items():
            if path not in shared and not isinstance(video, str):
                video.close()


class Viewer(ThreadingHTTPServer):
    def __init__(self, port, raw, dataset, labels, exports=None, auto=False):
        self.raw = raw.resolve()
        labels = labels.resolve()
        dataset = dataset.resolve() if dataset else None
        legacy = None
        if exports is None:
            exports = Path("dataset/lerobot")
            # Older CLI exports may occupy the entire default output directory.
            if has_dataset(exports):
                legacy = exports.resolve()
                exports = exports.with_name("lerobot-exports")
        exports = exports.resolve()
        require(not exports.is_relative_to(self.raw), "导出目录不能在 RAW 内")
        require(labels.suffix == ".json" and not any(labels.is_relative_to(p)
                for p in (self.raw, dataset, legacy, exports) if p), "请在输入数据目录之外指定 JSON 标注文件")
        self.labels = Labels(labels, self.raw)
        self.library = Catalog(self.raw)
        self.active = self.library
        self.report = None
        self.jobs = Jobs(self.raw, exports, dataset or legacy, self.activate, self.analyze)
        if dataset:
            self.activate(dataset)
        elif auto:
            for path in sorted(self.jobs.choices().values(), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    self.activate(path, strict=True)
                    break
                except Exception as exc:
                    print(f"跳过无法对照的数据集 {path} · {exc}", flush=True)
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"

    def analyze(self, output, full):
        from train.analytics.__main__ import build

        labels = self.labels.path
        build(self.raw, output, labels=labels if labels.is_file() else None,
              full_video=full, dataset=self.active.path)
        # Serve only the completed report for this job. No paths come from the browser.
        self.report = (self.jobs.snapshot()["id"], (output / "index.html").read_bytes())

    def activate(self, path, strict=False):
        view = Catalog(self.raw, path, self.library.videos) if path else self.library
        if strict:
            require(all(c.series and not c.errors for c in view.clips), "数据与当前 RAW 不匹配或质检异常")
        old, self.active = self.active, view
        if old is not self.library:
            old.close(self.library.videos)

    @property
    def clips(self):
        return self.active.clips

    @property
    def videos(self):
        return self.active.videos

    @property
    def instance(self):
        return self.active.instance

    def summaries(self, view):
        with self.labels.lock:
            return [dict(**c.summary(), label=self.labels.get(c)) for c in view.clips]

    def options(self, view):
        choices = self.jobs.choices()
        return dict(sources=self.summaries(self.library), root=str(self.jobs.root),
                    datasets=list(choices), setup=needs_setup(),
                    current=next((k for k, p in choices.items() if p == view.path), ""))

    def server_close(self):
        super().server_close()
        if self.jobs.thread:
            self.jobs.thread.join()
        self.active.close(self.library.videos)
        self.library.close({})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            self.close_connection = True

    def send_data(self, data, kind="application/json", status=200, *, report=False):
        if kind == "application/json":
            data = json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind if kind.startswith("image/") else kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if report:
            # The self-contained offline report has inline JS. Give it an opaque origin and no network.
            self.send_header("Content-Security-Policy", "sandbox allow-scripts; default-src 'none'; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                             "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        else:
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; "
                             "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        try:
            self.end_headers()
            self.wfile.write(data)
        except ConnectionError:
            # A cancelled browser fetch cannot receive a second (error) response.
            self.close_connection = True

    def do_GET(self):
        s = self.server
        if self.headers.get("Host") != s.host:
            return self.send_error(403)
        key = urlsplit(self.path).path[1:]
        try:
            if key in ASSETS:
                filename, kind = ASSETS[key]
                return self.send_data((STATIC / filename).read_bytes(), kind)
            view = s.active
            if key == "api/catalog":
                return self.send_data(dict(instance=view.instance, name=view.name, paired=bool(view.path),
                                           labels=str(s.labels.path), clips=s.summaries(view)))
            report = s.report
            if report and key == "api/report/" + report[0]:
                return self.send_data(report[1], "text/html", report=True)
            if key == "api/job":
                return self.send_data(s.jobs.snapshot())
            require(key.startswith(f"api/{view.instance}/"), "服务或数据集已更新，请刷新页面")
            key = key.removeprefix(f"api/{view.instance}/")
            if key == "options":
                return self.send_data(s.options(view))
            if match := re.fullmatch(r"clip/(\d+)", key):
                return self.send_data(view.clips[int(match[1])].series)
            if match := re.fullmatch(r"frame/(\d+)/(raw|lr)/(\d+)/(\d+)", key):
                clip = view.clips[int(match[1])]
                camera = clip.series["cameras"][int(match[3])]
                video, indices = clip.media[match[2], camera]
                decoder = view.videos[video]
                require(not isinstance(decoder, str), str(decoder))
                try:
                    image = decoder.preview(indices[int(match[4])])
                except (av.FFmpegError, ValueError, OSError) as exc:
                    raise ValueError(f"{camera} · {video.name} · {exc}") from exc
                return self.send_data(image, "image/jpeg")
            return self.send_error(404)
        except ConnectionError:
            pass
        except (OSError, LookupError, ValueError, RuntimeError) as exc:
            self.send_data(dict(error=str(exc)), status=422)

    def do_POST(self):
        s = self.server
        match = re.fullmatch(r"/api/([a-f0-9]+)/(?:label/(\d+)|job)", self.path)
        if (not match or self.headers.get("Host") != s.host
                or self.headers.get("Origin") != "http://" + s.host
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            view = s.active
            require(match[1] == view.instance, "服务或数据集已更改，请刷新页面")
            size = int(self.headers.get("Content-Length", "0"))
            require(0 < size <= (1024 if match[2] else 1024 * 1024), "请求长度异常")
            data = json.loads(self.rfile.read(size))
            require(isinstance(data, dict), "请求格式错误")
            if not match[2]:
                sources = {c["source"]: c for c in s.summaries(s.library)}
                return self.send_data(s.jobs.start(data, sources), status=202)
            clip = view.clips[int(match[2])]
            require(data["source"] == clip.source, "轨迹已更改，请刷新页面")
            record = s.labels.save(clip, data["outcome"], data["updated"])
            self.send_data(record)
        except (OSError, LookupError, ValueError, TypeError) as exc:
            self.send_data(dict(error=str(exc)), status=400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--exports", type=Path)
    parser.add_argument("--auto", action="store_true", help="open newest compatible export")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--labels", type=Path, default=Path("output/annotations.json"))
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--managed", action="store_true", help="stop on parent stdin EOF")
    args = parser.parse_args()
    with Viewer(args.port, args.raw, args.dataset, args.labels, args.exports, args.auto) as server:
        url = "http://" + server.host + "/"
        print(url, flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            if args.managed:
                def watch_parent():
                    try:
                        sys.stdin.read()
                    finally:
                        server.shutdown()

                Thread(target=watch_parent, daemon=True).start()
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
