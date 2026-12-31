"""Read MP4 headers when opening a catalog. Index and decode only requested videos."""
from collections import OrderedDict
from io import BytesIO
from threading import Lock

import av
from PIL import Image


class DecoderCache:
    """Limit decoders retained between requests for one catalog, not concurrent requests."""

    def __init__(self, capacity=8):
        self.capacity = capacity
        self.lock = Lock()
        self.recent = OrderedDict()

    def used(self, video):
        # Called after releasing the video's lock. An eviction may have to wait
        # for another request, so never evict while holding the cache lock.
        with self.lock:
            if video.container is None:
                return
            self.recent[video] = None
            self.recent.move_to_end(video)
            if len(self.recent) <= self.capacity:
                return
            oldest, _ = self.recent.popitem(last=False)
        oldest.close()


class Video:
    def __init__(self, path, *, fps=None, cache=None):
        self.cache = cache
        self.path = path
        self.lock = Lock()
        self.container = None
        self.index = -1
        self.fps = fps
        self.pts = None
        self.poster = None
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            self.shape = [stream.width, stream.height]
            self.count = stream.frames
            if fps and stream.average_rate and abs(float(stream.average_rate) - fps) > 0.01:
                raise ValueError("LeRobot 视频帧率异常")
            if fps and stream.start_time is not None and abs(stream.start_time * stream.time_base) >= 1e-4:
                raise ValueError("LeRobot 视频起点异常")
            # Some containers don't declare their frame count. Scan packets only in that case.
            if not self.count:
                self.pts = self._index(video, stream)
                self.count = len(self.pts)

    def _index(self, video, stream):
        # One sample per packet in the project's MP4s. B-frames can arrive out of display order.
        pts = []
        for packet in video.demux(stream):
            if not packet.size:
                continue
            if packet.is_corrupt or packet.pts is None:
                raise ValueError("视频包损坏或时间戳缺失")
            pts.append(packet.pts)
        if not pts or (self.count and len(pts) != self.count):
            raise ValueError("视频包数与文件头不符")
        pts.sort()
        if any(a == b for a, b in zip(pts, pts[1:])):
            raise ValueError("视频时间戳重复")
        if self.fps and any(abs(t * float(stream.time_base) - i / self.fps) >= 1e-4
                            for i, t in enumerate(pts)):
            raise ValueError("LeRobot 视频时基异常")
        return pts

    def _jpeg(self, frame):
        image = frame.to_image()
        image.thumbnail((960, 640), Image.Resampling.BILINEAR)
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def _check_frame(self, frame):
        if frame.is_corrupt or frame.pts is None or [frame.width, frame.height] != self.shape:
            raise ValueError("视频帧损坏、尺寸或时间戳异常")

    def preview(self, index):
        try:
            return self._preview(index)
        finally:
            if self.cache is not None:
                self.cache.used(self)

    def _preview(self, index):
        with self.lock:
            if not 0 <= index < self.count:
                raise ValueError("视频帧索引越界")
            # A trajectory's first aligned sample may be a few frames into the MP4.
            # Decode that short prefix once without indexing or retaining an open decoder.
            if self.poster is not None and self.poster[0] == index:
                return self.poster[1]
            if self.poster is None and self.container is None and index <= 8:
                with av.open(str(self.path)) as video:
                    stream = video.streams.video[0]
                    stream.codec_context.options = {"err_detect": "explode"}
                    for i, frame in enumerate(video.decode(stream)):
                        self._check_frame(frame)
                        if self.fps and abs(float(frame.pts * stream.time_base) - i / self.fps) >= 1e-4:
                            raise ValueError("LeRobot 视频时基异常")
                        if i == index:
                            self.poster = (index, self._jpeg(frame))
                            return self.poster[1]
                    raise ValueError("缺少视频帧")
            if self.container is None:
                video = av.open(str(self.path))
                try:
                    self.stream = video.streams.video[0]
                    self.stream.codec_context.options = {"err_detect": "explode"}
                    if self.pts is None:
                        self.pts = self._index(video, self.stream)
                except Exception:
                    video.close()
                    raise
                self.container = video
            target = self.pts[index]
            if self.index == index:
                return self.image
            if self.index < 0 or not self.index < index <= self.index + 8:
                self.container.seek(target, stream=self.stream, backward=True)
                self.iterator = self.container.decode(self.stream)
            self.index = -1
            for frame in self.iterator:
                self._check_frame(frame)
                if frame.pts == target:
                    self.image = self._jpeg(frame)
                    self.index = index
                    return self.image
                if frame.pts > target:
                    break
            raise ValueError("无法定位目标帧")

    def close(self):
        with self.lock:
            if self.container:
                self.container.close()
                self.container = self.stream = self.iterator = self.image = None
                self.index = -1


def inspect_videos(clips, shared=None):
    cache = DecoderCache()
    videos = dict(shared or {})
    for clip in clips:
        if not clip.series:
            continue
        for (kind, camera), (path, indices) in clip.media.items():
            if path not in videos:
                try:
                    videos[path] = Video(path, fps=clip.series["fps"] if kind == "lr" else None, cache=cache)
                except (ValueError, OSError, IndexError, av.FFmpegError) as exc:
                    videos[path] = str(exc)
            video = videos[path]
            if isinstance(video, str):
                clip.errors.append(f"{kind} · {camera} 解码失败 · {video}")
                continue
            clip.check(video.shape == clip.series["shape"][camera], f"{kind} · {camera} 尺寸异常")
            if kind == "raw":
                clip.check(video.count == clip.series["streams"][camera]["count"],
                           f"{camera} 视频文件头帧数不符")
            else:
                clip.check(video.count == clip.video_counts[camera], f"{camera} 分片总帧数不符")
                clip.check(indices.stop <= video.count, f"{camera} LeRobot 视频帧索引越界")
    return videos
