"""Exercise the Windows build independently of PowerShell and an existing checkout."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.name == "nt", "Windows launcher")
class WindowsBuild(unittest.TestCase):
    def test_clean_build_and_embedded_icons(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "SymArm & 测试"
            source = root / "launcher"
            source.mkdir(parents=True)
            for name in ("build.cmd", "SymArm.proj", "SymArm.xaml", "IconBuilder.cs",
                         "Bootstrap.cs", "Launcher.cs", "update.py"):
                shutil.copyfile(Path(__file__).with_name(name), source / name)

            def build():
                subprocess.run([os.environ["COMSPEC"], "/d", "/c", r"launcher\build.cmd"],
                               cwd=root, env=dict(os.environ, PATH=os.environ["SystemRoot"] + r"\System32"),
                               check=True, timeout=60)

            build()
            exe = root / "SymArm.exe"
            binary = exe.read_bytes()
            self.assertTrue(binary == (root / "output/launcher/SymArm.exe").read_bytes())
            self.assertTrue((source / "update.py").read_bytes() in binary)
            icon = (root / "output/icons/SymArm.ico").read_bytes()
            sizes = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
            self.assertEqual(struct.unpack_from("<HHH", icon), (0, 1, len(sizes)))
            for i, size in enumerate(sizes):
                w, h, depth, length, start = struct.unpack_from("<BB4xHII", icon, 6 + i * 16)
                self.assertEqual((w or 256, h or 256, depth), (size, size, 32))
                frame = icon[start:start + length]
                self.assertEqual(frame[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(struct.unpack_from(">II", frame, 16), (size, size))
                self.assertTrue(frame in binary, f"{size}px icon not embedded")

            mark = (root / "output/icons/SymArm.mark.png").read_bytes()
            self.assertTrue(b"SymArm.mark.png" in binary and mark in binary)
            # Starting a single EXE from a shortcut must not depend on the CWD or AppData.
            portable = root / "绿色版"
            portable.mkdir()
            program = portable / exe.name
            shutil.copyfile(exe, program)
            profile = root / "user-profile"
            launch = subprocess.run([program, "--offline", "--check"], cwd=folder,
                                    env=dict(os.environ, LOCALAPPDATA=str(profile), APPDATA=str(profile)),
                                    timeout=30)
            self.assertEqual(launch.returncode, 1)  # No Python on a first, offline launch.
            log = (portable / ".symarm/launcher.log").read_text(encoding="utf8")
            self.assertIn(f"Portable: {portable / '.symarm'}", log)
            self.assertFalse((Path(folder) / ".symarm").exists())
            self.assertFalse((profile / "SymArm").exists())

            stamp = exe.stat().st_mtime_ns
            build()
            self.assertEqual(exe.stat().st_mtime_ns, stamp)
            art = source / "SymArm.xaml"
            art.write_text(art.read_text(encoding="utf8").replace("#FFAC44", "#FF0044"), encoding="utf8")
            build()
            self.assertTrue(exe.read_bytes() != binary)
            self.assertTrue((root / "output/icons/SymArm.ico").read_bytes() != icon)
