"""Shared source map for the lightweight viewer and LeRobot validation."""
import json

MAPPING = "source_map.json"


def has_dataset(root):
    """Never place new exports inside an existing LeRobot dataset."""
    return (root / MAPPING).exists() or (root / "meta/info.json").is_file()


def legacy_mapping(path):
    """Identify older source maps by their contents, independent of their filename."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not {"fps", "total_frames", "episodes"} <= data.keys():
        return None
    episodes = data["episodes"]
    if not isinstance(episodes, list) or not episodes or not isinstance(episodes[0], dict):
        return None
    keys = {"source", "segment", "grid_start", "grid_end", "config_sha256"}
    return data if keys <= episodes[0].keys() else None


def read_mapping(root):
    """Prefer the current name, and never guess between multiple earlier maps."""
    path = root / MAPPING
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid mapping file: {path}")
        return json.loads(path.read_text(encoding="utf8"))

    match = None
    for candidate in root.glob("*.json"):
        data = legacy_mapping(candidate)
        if data is None:
            continue
        if match is not None:
            raise ValueError(f"存在多份来源映射，请指定一份命名为 {MAPPING}")
        match = data
    if match is None:
        raise FileNotFoundError(root / MAPPING)
    return match
