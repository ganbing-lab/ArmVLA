"""Server profiles, SSH authentication and explicit host-key trust."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from ipaddress import IPv6Address
import json
import os
from pathlib import Path
import tempfile

HOME = Path(os.getenv("APPDATA") or Path.home() / ".config") / "SymArm"
AUTH = ("SSH 密钥 / Agent", "密码")


@dataclass(frozen=True)
class Profile:
    host: str = ""
    port: str = "22"
    user: str = ""
    auth: str = AUTH[0]
    key: str = ""
    scripts: str = ""
    dataset: str = ""

    def validate(self):
        if not self.host or not self.user or any(c.isspace() for c in self.host + self.user):
            raise ValueError("请填写主机和用户名，主机只填 IP 或域名")
        if any(c in self.host for c in ",/\\[]|*?!@") or self.host.startswith("-"):
            raise ValueError("请填写单个 IP 或域名，端口单独填写")
        if ":" in self.host:
            try:
                IPv6Address(self.host)
            except ValueError as exc:
                raise ValueError("主机只填 IP 或域名，端口请单独填写") from exc
        if not self.port.isdecimal() or not 1 <= int(self.port) <= 65535:
            raise ValueError("端口范围为 1–65535")
        if self.auth not in AUTH:
            raise ValueError("认证方式无效")
        if self.auth == AUTH[0] and self.key and not Path(self.key).expanduser().is_file():
            raise ValueError("找不到指定的 SSH 私钥")


def load_profiles(home=HOME):
    path = home / "servers.json"
    if not path.exists():
        return {}
    records = json.loads(path.read_text(encoding="utf8"))
    return {name: Profile(**data) for name, data in records.items()}


def save_profiles(records, home=HOME):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = {name: asdict(profile) for name, profile in records.items()}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=home, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(f.name, home / "servers.json")


@contextmanager
def connect(profile, secret, confirm, home=HOME, known_hosts=None):
    import paramiko

    profile.validate()
    path = home / "known_hosts"

    class Verify:
        def missing_host_key(self, client, hostname, key):
            if not confirm(hostname, key.get_name(), key.fingerprint):
                raise ValueError("未确认服务器指纹，连接已取消")
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
            client.get_host_keys().add(hostname, key.get_name(), key)
            client.save_host_keys(str(path))

    with paramiko.SSHClient() as client:
        if path.exists():
            client.load_host_keys(str(path))
        # A previously confirmed SymArm pin takes precedence over other local records.
        name = profile.host if int(profile.port) == 22 else f"[{profile.host}]:{profile.port}"
        if name not in client.get_host_keys():
            client.load_system_host_keys(known_hosts)
        client.set_missing_host_key_policy(Verify())
        key_mode = profile.auth == AUTH[0]
        key = str(Path(profile.key).expanduser()) if key_mode and profile.key else None
        client.connect(profile.host, port=int(profile.port), username=profile.user,
                       password=None if key_mode else secret, passphrase=secret if key_mode else None,
                       key_filename=key, allow_agent=key_mode and not key, look_for_keys=key_mode and not key,
                       timeout=12, auth_timeout=20, banner_timeout=15, channel_timeout=20)
        with client.open_sftp() as sftp:
            sftp.get_channel().settimeout(30)
            yield sftp
