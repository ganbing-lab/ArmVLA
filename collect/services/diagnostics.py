"""Snapshot the effective settings and code revision."""
import hashlib
import json
import subprocess
import tomllib
from pathlib import Path


def save_json(folder, name, data):
    path = Path(folder, name)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                   encoding='utf8')
    tmp.replace(path)


def provenance(folder, config):
    root = Path(__file__).resolve().parents[2]
    save_json(folder, 'config.json', config)
    digest = hashlib.sha256(Path(folder, 'config.json').read_bytes()).hexdigest()
    try:
        revision = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True,
            stderr=subprocess.DEVNULL, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    project = root / 'pyproject.toml'
    version = tomllib.loads(project.read_text(encoding='utf8'))['project']['version'] if project.exists() else None
    return dict(config_sha256=digest, git_commit=revision, software_version=version)
