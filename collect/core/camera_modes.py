"""相机分辨率枚举与多路同时采集的测速规则。"""
import heapq
import itertools
import re
import subprocess
import sys

import cv2


# 无驱动模式列表时的探测请求；另加入设备默认值、驱动实际返回值和配置值。
COMMON_SIZES = (
    (4096, 2160), (3840, 2160), (3264, 2448), (2592, 1944), (2560, 1440),
    (2048, 1536), (1920, 1200), (1920, 1080), (1600, 1200), (1600, 900),
    (1280, 960), (1280, 800), (1280, 720), (1024, 768), (800, 600),
    (640, 480), (640, 360), (352, 288), (320, 240),
)


class CameraOpenError(RuntimeError):
    def __init__(self, device_id):
        self.device_id = device_id
        super().__init__(f'无法打开相机设备 {device_id}')


def capture(device_id):
    # DirectShow 编号与下面枚举设备、同名设备的顺序保持一致。
    backend = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY
    cap = cv2.VideoCapture(device_id, backend)
    if not cap.isOpened():
        cap.release()
        raise CameraOpenError(device_id)
    return cap


def configure(cap, size, fps):
    width, height = size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if sys.platform == 'win32':
        # USB 相机的高帧率档位常需 MJPG。驱动可拒绝，最终以出图为准。
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def recordable(size):
    # mp4v 对奇数边长会裁掉一行或一列。
    return all(isinstance(n, int) and 0 < n <= 65534 and n % 2 == 0 for n in size)


def parse_modes(output):
    modes = {}
    for w, h, rate in re.findall(r'\bs=(\d+)x(\d+)\s+fps=([\d.]+)', output):
        size = (int(w), int(h))
        if recordable(size):
            modes[size] = max(modes.get(size, 0), float(rate))
    return modes


def driver_modes(device_id):
    """可选的 FFmpeg DirectShow 枚举，同型号相机按同名序号区分。"""
    enumerate_devices = getattr(cv2.videoio_registry, 'enumerateDevices', None)
    if sys.platform != 'win32' or enumerate_devices is None:
        return {}
    try:
        # 新线程中只枚举 DSHOW 可能返回空；先枚举全部，再按实际采集后端过滤。
        devices = [d for d in enumerate_devices() if d.backend == cv2.CAP_DSHOW]
        name = next(d.cam_name for d in devices if d.cam_idx == device_id)
        index = sum(d.cam_name == name and d.cam_idx < device_id for d in devices)
        result = subprocess.run(
            ['ffmpeg', '-hide_banner', '-nostdin', '-list_options', 'true',
             '-f', 'dshow', '-video_device_number', str(index), '-i', f'video={name}'],
            capture_output=True, encoding='utf-8', errors='replace', timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        # -list_options 输出到 stderr，列完模式后通常以非零状态退出。
        return parse_modes(result.stderr)
    except (StopIteration, OSError, subprocess.TimeoutExpired, cv2.error, ValueError):
        return {}


def detect(cfg, cancel):
    modes = driver_modes(cfg.device_id)
    if cancel.is_set():
        raise InterruptedError("已取消相机检测")
    if modes:
        return modes

    cap = capture(cfg.device_id)
    try:
        default = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        for size in dict.fromkeys([default, (cfg.width, cfg.height), *COMMON_SIZES]):
            if cancel.is_set():
                raise InterruptedError('已取消相机检测')
            if not recordable(size):
                continue
            if size in modes:
                continue
            try:
                configure(cap, size, cfg.fps)
                ok, image = cap.read()
                if ok and image is not None:
                    h, w = image.shape[:2]
                    if recordable((w, h)):
                        modes[w, h] = None  # 未知上限，交给多路实测
            except cv2.error:
                continue
    finally:
        cap.release()
    if not modes:
        raise RuntimeError(f'设备 {cfg.device_id} 未检测到可录制的分辨率')
    return modes


def pixels(size):
    return size[0] * size[1]


def combinations(cameras, blocked=None):
    """Yield best first without materializing the product of all camera modes.

    The caller can block a prefix when opening the next device fails.
    """
    if blocked is None:
        blocked = set()
    choices = []
    for cam in cameras:
        cfg = cam.cfg
        if cfg.auto_resolution:
            sizes = [size for size, rate in cam.modes.items()
                     if rate is None or rate >= cfg.fps * 0.98]
            if not sizes:
                raise RuntimeError(f'{cfg.name} 没有支持 {cfg.fps} FPS 的分辨率，请检查设备')
        else:
            sizes = [(cfg.width, cfg.height)]
        choices.append(sorted(sizes, key=lambda size: (pixels(size), size), reverse=True))

    # Descending total pixels, smallest view, then dimensions in camera order.
    # Each step lowers one view by one rank. Only move rightward through the
    # indices, so every combination has exactly one path from the best one.
    queue = []

    def push(indices, first):
        sizes = tuple(options[i] for i, options in zip(indices, choices))
        areas = [pixels(size) for size in sizes]
        rank = (-sum(areas), -min(areas), tuple((-w, -h) for w, h in sizes))
        heapq.heappush(queue, (rank, indices, first, sizes))

    push((0,) * len(choices), 0)
    while queue:
        _, indices, first, sizes = heapq.heappop(queue)
        def prefix_length(sizes):
            return next((k for k in range(1, len(sizes)) if sizes[:k] in blocked), len(sizes))

        limit = prefix_length(sizes)
        if limit == len(sizes):
            yield sizes
            limit = prefix_length(sizes)  # The trial may just have blocked this prefix.
        for i in range(first, limit):
            if indices[i] + 1 < len(choices[i]):
                child = indices[:i] + (indices[i] + 1,) + indices[i+1:]
                push(child, i)


def measure(times, start, end, fps):
    """使用共同时间窗，包含首尾等待，避免缓冲突发或中途停流误判。"""
    if len(times) < 2:
        return 0., False
    span = times[-1] - times[0]
    hz = (len(times) - 1) / span if span > 0 else 0.
    gap = max(b - a for a, b in itertools.pairwise([start, *times, end]))
    stable = (hz >= fps * 0.98 and len(times) >= int((end - start) * fps * 0.98)
              and gap <= 2.5 / fps)
    return hz, stable
