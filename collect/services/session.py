"""Hardware-independent lifecycle and feedback channel."""
from dataclasses import dataclass
from queue import Queue
from threading import Lock


@dataclass(frozen=True)
class Cycle:
    timestamp: float
    position: tuple
    command_time: float
    command: tuple
    controller_time: float
    controller: tuple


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
                self.queue.put_nowait(cycle)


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
