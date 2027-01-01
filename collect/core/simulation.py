"""执行臂只读镜像。此文件也由 Arm-Sim 的独立 Python 直接运行。"""

import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import weakref


def _workspace(checkout):
    # A linked checkout points to its administrative directory. Git resolves
    # gitdir relative to the checkout and commondir relative to gitdir.
    link = checkout / '.git'
    if link.is_file():
        try:
            record = link.read_text(encoding='utf-8').strip()
            if record.startswith('gitdir: '):
                admin = checkout / record[len('gitdir: '):]
                common = (admin / 'commondir').read_text(encoding='utf-8').strip()
                git = (admin / common).resolve()
                if git.name == '.git' and git.is_dir():
                    return git.parent.parent
        except (OSError, ValueError, RuntimeError):
            pass
    return checkout.parent


def simulation_directory(directory, config_path):
    if directory:
        return (Path(config_path).resolve().parent / directory).resolve()
    repo = Path(__file__).resolve().parents[2]
    sibling = repo.parent / 'Arm-Sim'
    if sibling.is_dir():
        return sibling
    return _workspace(repo) / 'Arm-Sim'


class FeedbackViewer:
    """串口线程只替换最新整帧。转换、管道写入和进程管理均在后台进行。"""

    def __init__(self, bus, ids, calibration, directory, config_path):
        self.ids = tuple(int(i) for i in ids)
        self._id_set = set(self.ids)
        if len(self._id_set) != 7 or len(self.ids) != 7 or not all(0 <= i < 254 for i in self.ids):
            raise ValueError('仿真需要按 J1–J6、夹爪顺序配置七个不同的执行臂 ID')
        # Preview frames are pushed directly by the virtual encoders, without serial polling.
        self._bus = weakref.proxy(bus) if bus is not None else None
        self._cal = calibration
        self._root = simulation_directory(directory, config_path)
        self.last_read = time.perf_counter()
        self.latest = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='arm-feedback', daemon=True)
        self._process = None

    def start(self):
        self._thread.start()

    def observe(self, positions):
        if self._stop.is_set() or not self._id_set.issubset(positions):
            return
        self.last_read = time.perf_counter()
        values = tuple(positions[i] for i in self.ids)
        if all(v is not None and 0 <= v <= 4095 for v in values):
            self.latest = self.last_read, values

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=0.8)
        # 若窗口卡死导致管道写阻塞，结束自己的子进程以释放写端。
        if self._thread.is_alive() and self._process is not None:
            try:
                self._process.terminate()
            except OSError:
                logging.exception('无法结束仿真窗口')

    def _run(self):
        python = self._root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        model = self._root / 'model' / 'arm.xml'
        try:
            if not model.is_file():
                raise FileNotFoundError(model)
            command = [str(python), '-I', '-B', str(Path(__file__).resolve()), str(model)]
            if self._bus is None:
                command.append('--preview')
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE, bufsize=0,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            sent = None
            while not self._stop.wait(0.02):
                code = self._process.poll()
                if code is not None:
                    if code:
                        logging.warning('仿真窗口异常退出，退出码 %s', code)
                    break
                if self._bus is not None:
                    self._bus._poll_simulation()
                sample = self.latest
                if sample is not None and sample is not sent:
                    stamp, values = sample
                    angles = [self._cal.enc_to_rad(i, v) for i, v in zip(self.ids, values)]
                    line = json.dumps([stamp, angles], allow_nan=False) + '\n'
                    self._process.stdin.write(line.encode('ascii'))
                    sent = sample
        except (ReferenceError, BrokenPipeError):
            pass  # 总线已释放或用户关闭了窗口。
        except Exception:
            logging.exception('执行臂仿真停止，请检查 %s 和串口连接', self._root)
        finally:
            self._stop.set()
            if self._process is not None:
                self._process.stdin.close()
                try:
                    self._process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()


def run_viewer(model_path, *, preview=False):
    # 只在子进程中加载 MuJoCo，不导入采集端、不打开串口。
    import mujoco as mj
    import mujoco.viewer

    source = 'Skydive preview' if preview else 'Executor encoders'
    model = mj.MjModel.from_xml_path(model_path)
    data = mj.MjData(model)
    names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'grip']
    joints = [model.joint(name).qposadr[0] for name in names]
    latest = None
    disconnected = threading.Event()

    def receive():
        nonlocal latest
        try:
            # 使用独立缓冲区，避免手动关窗时读线程持有标准输入的缓冲锁。
            with open(sys.stdin.fileno(), 'rb', closefd=False) as stream:
                for line in stream:
                    latest = json.loads(line)
        finally:
            disconnected.set()

    threading.Thread(target=receive, daemon=True).start()
    if disconnected.is_set():
        return
    mj.mj_forward(model, data)
    with mj.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as view:
        while view.is_running() and not disconnected.is_set():
            sample = latest
            status = 'WAITING FOR PREVIEW' if preview else 'WAITING FOR EXECUTOR FEEDBACK'
            with view.lock():
                # Arm-Sim 把所有臂体网格放在组 2；首帧前不展示假定姿态。
                view.opt.geomgroup[2] = int(sample is not None)
                if sample is not None:
                    stamp, angles = sample
                    age = time.perf_counter() - stamp
                    status = 'LIVE' if age < 0.25 else f'STALE   {age:.1f} s'
                    data.qpos[joints] = angles
                    mj.mj_forward(model, data)
            view.set_texts([(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                             source + '  |  ' + status, '')])
            view.sync()
            disconnected.wait(1 / 60)


if __name__ == '__main__':
    run_viewer(sys.argv[1], preview='--preview' in sys.argv[2:])
