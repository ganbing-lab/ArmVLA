"""Hardware-independent lifecycle and feedback channel."""
from dataclasses import dataclass
from queue import Full, Queue
from threading import Lock, Thread
from typing import NamedTuple


class JointTelemetry(NamedTuple):
    velocity_rad_s: float
    current_ma: float
    load_pct: float


@dataclass(frozen=True)
class Cycle:
    timestamp: float
    position: tuple
    command_time: float
    command: tuple
    controller_time: float
    controller: tuple
    telemetry: tuple[JointTelemetry, ...] | None = None


class SampleChannel:
    """One recorder. Detaching provides a barrier before draining."""
    def __init__(self):
        self.lock = Lock()
        self.queue = None

    def attach(self):
        with self.lock:
            if self.queue is not None:
                raise RuntimeError("采样通道正在使用")
            self.queue = Queue(maxsize=4096)
            return self.queue

    def detach(self):
        with self.lock:
            self.queue = None

    def publish(self, cycle):
        with self.lock:
            if self.queue is not None:
                try:
                    self.queue.put_nowait(cycle)
                except Full as exc:
                    raise RuntimeError('控制周期队列已满，录制无效') from exc


def release_devices(mirror, executor, controller, bus):
    """Keep ownership on a join timeout. Never close a live worker's bus."""
    if mirror is not None:
        mirror.stop()
    errors = []
    for label, device, method in (
        ('关闭执行臂扭矩', executor, 'disable_torque'),
        ('关闭操控臂扭矩', controller, 'disable_torque'),
        ('关闭串口', bus, 'close'),
    ):
        if device is not None:
            try:
                getattr(device, method)()
            except Exception as exc:
                errors.append(f'{label}失败: {exc}')
    return errors


class RecordingJob(Thread):
    """Own one start (including rollback) or save operation outside Tk."""

    def __init__(self, recorder, *, start_options=None):
        super().__init__(name='episode-start' if start_options is not None else 'episode-save',
                         daemon=True)
        self.recorder = recorder
        self.start_options = start_options
        self.stop_requested = False
        self.error = None

    def run(self):
        try:
            if self.start_options is not None:
                self.recorder.start(**self.start_options)
            else:
                self.recorder.stop()
        except Exception as exc:
            self.error = exc
