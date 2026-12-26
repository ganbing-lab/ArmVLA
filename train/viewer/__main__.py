"""A loopback-only review server. Static files, plots and annotations stay local."""
import argparse
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4
import webbrowser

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
        return self.records.get(clip.source, {"outcome": clip.outcome, "updated": None})

    def save(self, clip, outcome, previous):
        require(outcome in OUTCOMES and clip.series, "无法标注此轨迹")
        with self.lock:
            require(previous == self.get(clip)["updated"], "标注已更改，请刷新后再试")
            record = dict(outcome=outcome, updated=datetime.now(timezone.utc).isoformat(), task=clip.task)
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


class Viewer(ThreadingHTTPServer):
    def __init__(self, port, raw, dataset, labels):
        labels = labels.resolve()
        require(labels.suffix == ".json" and not any(labels.is_relative_to(p.resolve())
                for p in (raw, dataset) if p), "请在输入数据目录之外指定 JSON 标注文件")
        self.instance = uuid4().hex
        self.labels = Labels(labels, raw)
        self.clips = load(raw, dataset)
        self.videos = inspect_videos(self.clips)
        self.name = (dataset or raw).name
        self.paired = bool(dataset)
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"

    def server_close(self):
        super().server_close()
        for v in self.videos.values():
            if not isinstance(v, str):
                v.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, data, kind="application/json", status=200):
        if kind == "application/json":
            data = json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind if kind.startswith("image/") else kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = self.server
        if self.headers.get("Host") != s.host:
            return self.send_error(403)
        key = urlsplit(self.path).path[1:]
        try:
            if key in ASSETS:
                filename, kind = ASSETS[key]
                return self.send_data((STATIC / filename).read_bytes(), kind)
            if key == "api/catalog":
                return self.send_data(dict(instance=s.instance, name=s.name, paired=s.paired, labels=str(s.labels.path),
                                           clips=[dict(**c.summary(), label=s.labels.get(c))
                                                  for c in s.clips]))
            require(key.startswith(f"api/{s.instance}/"), "服务已更新，请刷新页面")
            key = key.removeprefix(f"api/{s.instance}/")
            if match := re.fullmatch(r"clip/(\d+)", key):
                return self.send_data(s.clips[int(match[1])].series)
            if match := re.fullmatch(r"frame/(\d+)/(raw|lr)/(\d+)/(\d+)", key):
                clip = s.clips[int(match[1])]
                camera = clip.series["cameras"][int(match[3])]
                video, indices = clip.media[match[2], camera]
                decoder = s.videos[video]
                require(not isinstance(decoder, str), str(decoder))
                return self.send_data(decoder.preview(indices[int(match[4])]), "image/jpeg")
            return self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, LookupError, ValueError, RuntimeError) as exc:
            self.send_data(dict(error=str(exc)), status=422)

    def do_POST(self):
        s = self.server
        match = re.fullmatch(r"/api/([a-f0-9]+)/label/(\d+)", self.path)
        if (not match or self.headers.get("Host") != s.host
                or self.headers.get("Origin") != "http://" + s.host
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            require(0 < size <= 1024, "请求长度异常")
            data = json.loads(self.rfile.read(size))
            clip = s.clips[int(match[2])]
            require(match[1] == s.instance and data["source"] == clip.source,
                    "服务或源轨迹已更改，请刷新页面")
            record = s.labels.save(clip, data["outcome"], data["updated"])
            self.send_data(record)
        except (OSError, LookupError, ValueError, TypeError) as exc:
            self.send_data(dict(error=str(exc)), status=400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--labels", type=Path, default=Path("output/annotations.json"))
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    print("正在核对轨迹并解码视频…", flush=True)
    with Viewer(args.port, args.raw, args.dataset, args.labels) as server:
        url = "http://" + server.host + "/"
        print(url, flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
