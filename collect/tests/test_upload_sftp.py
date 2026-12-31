"""End-to-end loopback SSH/SFTP checks. No external hosts or user credentials."""
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import secrets
import socket
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import Mock

from collect.upload.plan import BLOCK, Cancelled, prepare
from collect.upload.server import AUTH, Profile, connect
from collect.upload.transfer import upload

try:
    import paramiko
except ModuleNotFoundError:
    paramiko = None


def guarded(method):
    def dispatch(*args):
        try:
            return method(*args)
        except OSError as exc:
            return paramiko.SFTPServer.convert_errno(exc.errno)
    return dispatch


def filesystem(root):
    class Files(paramiko.SFTPServerInterface):
        def local(self, path):
            local = (root / path.lstrip("/")).resolve()
            if not local.is_relative_to(root):
                raise PermissionError()
            return local

        @guarded
        def lstat(self, path):
            return paramiko.SFTPAttributes.from_stat(self.local(path).lstat())

        @guarded
        def mkdir(self, path, attrs):
            self.local(path).mkdir()
            return paramiko.SFTP_OK

        @guarded
        def list_folder(self, path):
            return [paramiko.SFTPAttributes.from_stat(p.lstat(), p.name) for p in self.local(path).iterdir()]

        @guarded
        def open(self, path, flags, attrs):
            fd = os.open(self.local(path), flags | getattr(os, "O_BINARY", 0))
            handle = paramiko.SFTPHandle(flags)
            mode = "r+b" if flags & os.O_RDWR else "wb" if flags & os.O_WRONLY else "rb"
            handle.readfile = handle.writefile = os.fdopen(fd, mode)
            return handle

        @guarded
        def rename(self, source, target):
            if self.local(target).exists():
                return paramiko.SFTP_FAILURE
            self.local(source).rename(self.local(target))
            return paramiko.SFTP_OK

    return Files


@unittest.skipUnless(paramiko, "requires uv sync --extra upload")
class SftpTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.remote = self.home / "remote"
        self.remote.mkdir()
        self.secret = secrets.token_hex(16)
        self.user_key = paramiko.RSAKey.generate(2048)
        self.server_key = paramiko.RSAKey.generate(2048)
        self.known = self.home / "known"
        self.known.touch()
        self.cancel = Event()
        self.progress = Mock()
        self.key_path = self.home / "id"
        self.user_key.write_private_key_file(str(self.key_path), password=self.secret)
        self.code = self.home / "code"
        self.code.mkdir()
        self.script = self.code / "训练 脚本.py"
        self.script.write_bytes(b"# fixture\n" * (BLOCK // 2))
        (self.code / "sub").mkdir()
        (self.code / "sub/empty.py").touch()
        self.plan = prepare("scripts", str(self.code), "/srv/项目", "model", self.cancel, self.progress)
        self.out = self.remote / "srv/项目/model"

    @contextmanager
    def service(self):
        class Auth(paramiko.ServerInterface):
            def check_auth_password(server, username, password):
                if (username, password) == ("test", self.secret):
                    return paramiko.AUTH_SUCCESSFUL
                return paramiko.AUTH_FAILED

            def check_auth_publickey(server, username, key):
                if username == "test" and key == self.user_key:
                    return paramiko.AUTH_SUCCESSFUL
                return paramiko.AUTH_FAILED

            def check_channel_request(server, kind, chanid):
                return paramiko.OPEN_SUCCEEDED if kind == "session" else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            sock.settimeout(.1)
            stop = Event()
            transports = []

            def serve():
                while not stop.is_set():
                    try:
                        connection, _ = sock.accept()
                    except socket.timeout:
                        continue
                    transport = paramiko.Transport(connection)
                    transports.append(transport)
                    transport.add_server_key(self.server_key)
                    transport.set_subsystem_handler("sftp", paramiko.SFTPServer, filesystem(self.remote))
                    transport.start_server(event=Event(), server=Auth())

            worker = Thread(target=serve, daemon=True)
            worker.start()
            try:
                yield Profile("127.0.0.1", str(sock.getsockname()[1]), "test", AUTH[1])
            finally:
                stop.set()
                worker.join(3)
                for transport in transports:
                    transport.close()

    def session(self, profile, confirm):
        return connect(profile, self.secret, confirm, self.home, str(self.known))

    def test_authentication_pin_and_no_shell(self):
        with self.service() as profile:
            with self.assertRaisesRegex(ValueError, "未确认"), self.session(profile, Mock(return_value=False)):
                self.fail("unknown host accepted")
            self.assertFalse((self.home / "known_hosts").exists())
            prompt = Mock(return_value=True)
            with self.session(profile, prompt) as sftp:
                self.assertEqual(sftp.normalize("."), "/")
            prompt.assert_called_once()
            self.assertEqual(prompt.call_args.args[2], self.server_key.fingerprint)
            keyed = replace(profile, auth=AUTH[0], key=str(self.key_path))
            with self.session(keyed, prompt) as sftp:
                self.assertEqual(sftp.listdir("/"), [])
            self.server_key = paramiko.RSAKey.generate(2048)
            with self.assertRaises(paramiko.BadHostKeyException), self.session(profile, prompt):
                self.fail("changed host accepted")
            prompt.assert_called_once()

    def test_disconnect_resume_readback_and_conflicts(self):
        def interrupt(stage, *args):
            if stage == "上传":
                self.cancel.set()

        with self.service() as profile:
            with self.session(profile, Mock(return_value=True)) as sftp:
                with self.assertRaises(Cancelled):
                    upload(sftp, self.plan, self.cancel, interrupt)
            self.assertFalse(self.out.exists())
            partial, = self.out.parent.glob("*.part")
            self.assertEqual((partial / self.script.name).stat().st_size, BLOCK)
            self.cancel.clear()
            with self.session(profile, Mock(return_value=False)) as sftp:
                sent = upload(sftp, self.plan, self.cancel, self.progress)
                self.assertEqual(sent, self.plan.total - BLOCK)
                self.assertFalse(partial.exists())
                self.assertEqual((self.out / self.script.name).read_bytes(), self.script.read_bytes())
                self.assertEqual((self.out / "sub/empty.py").stat().st_size, 0)
                self.assertEqual(upload(sftp, self.plan, self.cancel, self.progress), 0)
                changed = b"x" * self.plan.total
                (self.out / self.script.name).write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "远端内容不同"):
                    upload(sftp, self.plan, self.cancel, self.progress)
                self.assertEqual((self.out / self.script.name).read_bytes(), changed)
                (self.out / "other.txt").touch()
                with self.assertRaisesRegex(ValueError, "额外文件"):
                    upload(sftp, self.plan, self.cancel, self.progress)

    def test_multiple_read_batches_and_failed_verification(self):
        self.script.write_bytes(b"x" * (BLOCK * 10 + 3))
        plan = prepare("scripts", str(self.code), "/srv/项目", "model", self.cancel, self.progress)
        with self.service() as profile, self.session(profile, Mock(return_value=True)) as sftp:
            # Simulate changed content on the server after the new file has been closed.
            from unittest.mock import patch
            from collect.upload.transfer import checksum

            def damaged(client, path, size, cancel, progress):
                if size:
                    target = self.remote / str(path).lstrip("/")
                    with target.open("r+b") as f:
                        f.write(b"!")
                return checksum(client, path, size, cancel, progress)

            with patch("collect.upload.transfer.checksum", damaged), self.assertRaisesRegex(ValueError, "回读"):
                upload(sftp, plan, self.cancel, self.progress)
            self.assertFalse(self.out.exists())

    def test_damaged_prefix_is_not_appended(self):
        with self.service() as profile, self.session(profile, Mock(return_value=True)) as sftp:
            def interrupt(stage, *args):
                if stage == "上传":
                    self.cancel.set()
            with self.assertRaises(Cancelled):
                upload(sftp, self.plan, self.cancel, interrupt)
            partial, = self.out.parent.glob("*.part")
            (partial / self.script.name).write_bytes(b"bad")
            self.cancel.clear()
            with self.assertRaisesRegex(ValueError, "断点前"):
                upload(sftp, self.plan, self.cancel, self.progress)
            self.assertFalse(self.out.exists())
