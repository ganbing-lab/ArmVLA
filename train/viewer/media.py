"""Index video presentation timestamps once, then serve synchronized previews."""
from io import BytesIO
from threading import Lock

import av
from PIL import Image


class Video:
    def __init__(self, path):
        self.path = path
        self.lock = Lock()
        self.container = None
        self.index = -1
        self.pts = []
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            stream.codec_context.options = {"err_detect": "explode"}
            self.shape = [stream.width, stream.height]
            self.unit = float(stream.time_base)
            for frame in video.decode(stream):
                if (frame.is_corrupt or frame.pts is None
                        or (self.pts and frame.pts <= self.pts[-1])
                        or [frame.width, frame.height] != self.shape):
                    raise ValueError("视频帧损坏或时间戳异常")
                self.pts.append(frame.pts)
        if not self.pts:
            raise ValueError("视频为空")

    def preview(self, index):
        with self.lock:
            if self.container is None:
                self.container = av.open(str(self.path))
                self.stream = self.container.streams.video[0]
            target = self.pts[index]
            if self.index == index:
                return self.image
            if self.index < 0 or not self.index < index <= self.index + 8:
                self.container.seek(target, stream=self.stream, backward=True)
                self.iterator = self.container.decode(self.stream)
            self.index = -1
            for frame in self.iterator:
                if frame.pts == target:
                    image = frame.to_image()
                    image.thumbnail((960, 640), Image.Resampling.BILINEAR)
                    buf = BytesIO()
                    image.save(buf, format="JPEG", quality=88)
                    self.image = buf.getvalue()
                    self.index = index
                    return self.image
                if frame.pts > target:
                    break
            raise ValueError("无法定位目标帧")

    def close(self):
        if self.container:
            self.container.close()


def inspect_videos(clips):
    videos = {}
    expected = {}
    for clip in clips:
        if not clip.series:
            continue
        for (kind, camera), (path, indices) in clip.media.items():
            if path not in videos:
                try:
                    videos[path] = Video(path)
                except (ValueError, OSError, IndexError, av.FFmpegError) as exc:
                    videos[path] = str(exc)
            video = videos[path]
            if isinstance(video, str):
                clip.errors.append(f"{kind} · {camera} 解码失败 · {video}")
                continue
            clip.check(video.shape == clip.series["shape"][camera], f"{kind} · {camera} 尺寸异常")
            if kind == "raw":
                clip.check(len(video.pts) == clip.series["streams"][camera]["count"],
                           f"{camera} 实际视频帧数不符")
            else:
                count = expected.get(path, 0)
                clip.check(indices.start == count, f"{camera} 视频片段不连续")
                expected[path] = indices.stop
                clip.check(indices.stop <= len(video.pts) and all(
                    abs(video.pts[n]*video.unit - n/clip.series["fps"]) < 1e-4 for n in indices),
                    f"{camera} LeRobot 视频时基异常")
    for clip in clips:
        for (kind, c), (path, _) in clip.media.items():
            if kind == "lr" and path in expected:
                clip.check(expected[path] == len(videos[path].pts), f"{c} 分片总帧数不符")
    return videos
