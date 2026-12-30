"""Drive the production mirror, sample channel, CSV writers and MP4 writers."""
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from collect.config import load_config
from collect.core.camera import Frame, cameras_from_config
from collect.core.recorder import EpisodeRecorder
from collect.services.session import release_devices
from .rig import build_rig


def settings():
    config = load_config()
    config.update(serial={"port": "virtual"}, simulation={"enabled": False}, virtual_hardware=True)
    config["recording"].update(output_dir="raw", read_executor_feedback=True, fps=30, mirror_hz=50)
    config["cameras"] = {
        name: dict(device_id=i, width=w, height=h, fps=30, auto_resolution=False, rotate_180=False)
        for i, (name, w, h) in enumerate((("chest", 320, 180), ("wrist", 160, 120)))
    }
    return config


def write_frame(camera, index, stamp):
    cfg = camera.cfg
    color = (20, 45, 180) if cfg.name == "chest" else (185, 45, 25)
    image = np.full((cfg.height, cfg.width, 3), color, np.uint8)
    cv2.circle(image, (10 + index * 4 % (cfg.width - 20), cfg.height // 2), 8, (80, 230, 65), -1)
    cv2.putText(image, f"{cfg.name} {index}", (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255))
    with camera._write_lock:
        camera._write_frame(Frame(image, stamp))


def capture(root, seconds=3, scenario="normal"):
    """Write one episode. Expected fault scenarios must fail closed with a quality report."""
    if type(seconds) is not int or not 2 <= seconds <= 30:
        raise ValueError("duration must be 2–30 whole seconds")
    if scenario not in ("normal", "servo_status", "camera_gap"):
        raise ValueError("unknown scenario")
    cfg = settings()
    bus, mirror = build_rig(cfg, fault=scenario == "servo_status")
    cameras = cameras_from_config(cfg["cameras"])
    recorder = EpisodeRecorder(mirror, cameras, root, config=cfg, clock=lambda: bus.ser.now)
    try:
        recorder.start(language="虚拟双摄回归测试", task="virtual")
        try:
            if scenario == "servo_status":
                # This scenario also exercises the threaded watchdog and three-miss latch.
                failed = threading.Event()
                def on_error(error):
                    # As in App._fault, retain the first cause even if no MP4 frame was written.
                    recorder.invalidate(str(error))
                    failed.set()

                mirror.on_error = on_error
                mirror.start()
                if not failed.wait(5):
                    raise AssertionError("mirror did not stop after a servo fault")
                mirror.stop()
                if "ID 7 状态 0x20" not in str(mirror.fault) or bus.ser.writes != 3:
                    raise AssertionError(f"unexpected mirror fault: {mirror.fault}")
            else:
                frame = 0
                for step in range(seconds * 50):
                    # Use a generous real IO deadline. All recorded times come from the virtual bus.
                    if not mirror._tick(deadline=time.perf_counter() + 1):
                        raise AssertionError(f"incomplete virtual cycle {step}")
                    while frame * 50 < (step + 1) * 30:
                        for name, camera in cameras.devices.items():
                            if scenario == "camera_gap" and name == "wrist" and 15 <= frame < 27:
                                continue
                            write_frame(camera, frame, frame / 30 + .002)
                        frame += 1
                bus.ser.now = float(seconds)
        except Exception as exc:
            recorder.invalidate(str(exc))
            raise
        finally:
            try:
                recorder.stop()
            except RuntimeError:
                if scenario == "normal":
                    raise
    finally:
        errors = release_devices(mirror, mirror.executor_arm, mirror.controller_arm, bus)
        if errors or any(bus.ser.torque.values()) or not bus.ser.closed:
            raise RuntimeError(f"virtual cleanup failed: {errors}")

    directory = Path(recorder.last_episode_dir)
    quality = json.loads((directory / "quality.json").read_text(encoding="utf8"))
    meta_file = directory / "meta.json"
    if scenario == "normal":
        meta = json.loads(meta_file.read_text(encoding="utf8"))
        if not (quality["valid"] and meta["test_only"] and meta["telemetry_source"] == "simulated"
                and meta["num_frames"] == seconds * 50 == bus.ser.writes
                and meta["frame_counts"] == {"chest": seconds * 30, "wrist": seconds * 30}
                and meta["training_candidate"]):
            raise AssertionError("incomplete or unmarked virtual capture")
    else:
        expected = "ID 7 状态 0x20" if scenario == "servo_status" else "wrist 时间戳中断"
        if quality["valid"] or meta_file.exists() or expected not in quality.get("reason", ""):
            raise AssertionError(f"unexpected fault handling: {quality}")
    return dict(episode=directory.name, scenario=scenario, commands=bus.ser.writes,
                valid=quality["valid"], reason=quality.get("reason"), released=True)
