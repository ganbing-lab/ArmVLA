"""Camera identifiers are shared by YAML, RAW filenames and LeRobot features.

Keep this module free of capture and training dependencies.
"""
import re


def camera_names(names):
    """Validate before constructing paths, including Windows aliases and collisions."""
    if not isinstance(names, list) or not names:
        raise ValueError("至少需要一路相机")
    seen = set()
    for name in names:
        if (not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,64}", name)
                or re.fullmatch(r"joints|con|prn|aux|nul|(?:com|lpt)[1-9¹²³]", name, re.I)):
            raise ValueError(f"无效或保留的相机名: {name!r}")
        key = name.upper().casefold()
        if key in seen:
            raise ValueError(f"重复相机名: {name}")
        seen.add(key)
    return names


def episode_cameras(meta, config):
    """The recorded order is authoritative. Never consult the current machine's YAML."""
    names = camera_names(meta["cameras"])
    settings = config["cameras"]
    if (not isinstance(settings, dict) or set(settings) != set(names)
            or not isinstance(meta["frame_counts"], dict) or set(meta["frame_counts"]) != set(names)
            or meta["timestamp_files"] != {name: f"{name}_frames.csv" for name in names}):
        raise ValueError("相机列表、配置快照、frame_counts 或 timestamp_files 不一致")
    for name in names:
        if type(meta["frame_counts"][name]) is not int or meta["frame_counts"][name] <= 0:
            raise ValueError(f"{name} 帧数无效")
    return names
