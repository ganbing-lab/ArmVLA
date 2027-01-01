# SymArm 灵臂共生

SymArm 灵臂共生是一款面向人机协作的背负式机械臂，旨在成为使用者的“第二双手”，在装配过程中协助递送工具、扶稳零件。

**[下载 SymArm.exe（Windows x64 绿色版）](https://github.com/ganbing-lab/ArmVLA/releases/download/v1.0.0/SymArm.exe)**　·　[v1.0.0 发布说明](https://github.com/ganbing-lab/ArmVLA/releases/tag/v1.0.0)　·　[SHA-256 校验文件](https://github.com/ganbing-lab/ArmVLA/releases/download/v1.0.0/SymArm.exe.sha256)　·　[安装与更新指南](docs/launcher.md)

## 快速开始

1. 将 `SymArm.exe` 放进一个单独的可写文件夹。需要校验文件时，参照[下载与校验](docs/launcher.md#下载与校验)。
2. 双击 EXE。首次启动需要联网，启动器会下载工作台、安装 Python 和依赖，完成后自动打开工作台。无需预装 Git、Python 或 uv。
3. 没有机械臂也能试用。选择「虚拟硬件测试」，勾选「仅测试采集与故障场景，跳过转换验证」，点「开始测试」。完成后到「数据集」点「最近虚拟录制」，再点「打开数据集 WebUI」回放。

**已有项目源码**时，在[本地项目](docs/launcher.md#本地项目)根目录双击 `SymArm.cmd`，它会生成或更新 `SymArm.exe` 并打开本地工作台。源码由你自行更新。

**独立版**会从 GitHub 的 `master` 自动更新工作台和依赖。启动器本身需手动替换。换位置时，请[搬移整个安装目录](docs/launcher.md#搬移与清理)以保留环境和录制。

## 项目简介

- **软件系统**记录多视角视频、关节状态和控制指令，为机械臂从人工示教中学习操作提供数据。
- **机械臂系统**通过主从控制让六关节执行臂和夹爪复现操作者的动作。
- **背负系统**的设计重点是适配不同体型，并在机械臂伸展和收回时合理分配肩部与腰部的载荷。

## 机器人学习框架

自研硬件与采集系统负责记录可复用的 RAW v2 示教。独立转换环境在本地生成并验证 LeRobotDataset v3.0。后续策略共享这一数据接口，优先接入 ACT、SmolVLA 和 X-VLA。

- [分层架构、独立环境与转换命令](docs/training.md)
- [数据字段、时间同步和质量门槛](docs/data_format.md)
- [示教数据分析、关节范围与重采样比较](docs/dataset_analytics.md)
- [三条真实轨迹的回读报告](docs/lerobot_validation.md)
- [机器人数据集查看器、任务标注与一键转换](docs/dataset_viewer.md)

无需设备或新示教即可运行[虚拟双臂、双摄和故障回归](docs/virtual_hardware.md)。模拟输出仅供测试。

**示教方案：** 操控臂（舵机11-17）扭矩关闭，由人手操控；其中11-16号关节一一控制执行臂1-6号，17号作为循环增量旋钮控制7号夹爪开合，每转一圈对应一次夹爪全行程，到达开合限位后继续同向转动不会造成跳变。摄像头安装在执行臂上，录制的是执行臂视角。

**开发环境：** 数据采集在 Windows 端完成，数据转换和官方回读已在 Windows CPU 环境验证，Linux GPU 训练在规划中。

---

## 目录结构

下文中的 `collect/`、`train/`、`dataset/` 和 `output/` 都相对于工作台根目录。源码版使用仓库根目录，独立版使用 EXE 旁的 `.symarm\app\`。具体位置见[文件路径对照表](docs/launcher.md#文件放在哪里)。

```
<项目根目录>/
├── SymArm.cmd                  # Windows 源码版入口，生成或更新 SymArm.exe
├── launcher/                   # 启动器源码、图标、构建脚本与更新逻辑
├── collect/                    # 【Windows】数据采集端
│   ├── core/
│   │   ├── servo.py            # Feetech舵机串口通信（读/写/SYNC）
│   │   ├── mirror.py           # 操控臂→执行臂镜像 + 执行臂实际位置回读
│   │   ├── camera.py           # 可配置多相机采集、逐帧时间戳
│   │   └── recorder.py         # episode 录制（关节状态、指令、视频与时间戳）
│   ├── ui/
│   │   ├── workbench.py        # 工作台入口
│   │   ├── app.py              # 采集控制界面（启动/停止/标注语言指令）
│   │   └── dataset_viewer.py   # 数据集查看/编辑/导出
│   ├── tests/                  # 无硬件单元测试
│   │   ├── test_servo.py       # 舵机协议/标定
│   │   ├── test_mirror.py      # 镜像映射/钳位/实际位置回读
│   │   ├── test_camera.py      # 视频逐帧时间戳 sidecar
│   │   └── test_recorder.py    # episode命名/CSV/meta/异常回滚
│   ├── config.yaml             # 串口、舵机映射、相机参数配置
│   └── requirements.txt        # Windows端依赖
│
├── train/                      # 独立的机器人学习环境
│   ├── viewer/                 # 数据集 WebUI 与独立查看器环境
│   ├── convert/
│   │   ├── align.py            # 执行臂回读和未来一步指令对齐
│   │   ├── raw.py              # RAW v2 预检、视频解码与分段
│   │   ├── to_lerobot.py       # 本地导出与发布
│   │   ├── writer.py           # 按源轨迹流式编码、分段写表与快检
│   │   └── validate.py         # 官方回读和逐行核验
│   ├── evaluation/            # 源录制划分、模型适配、动作块误差与延迟
│   ├── observations.py        # 按特征选择、归一化和拼接训练输入
│   ├── configs/                # 可选 LingBot 适配草案
│   ├── requirements*.txt       # 独立的转换依赖和平台版本
│   └── tests/                  # 时间同步、异常输入和官方往返测试
│
├── deploy/                     # 【Linux→Windows】部署与推理
│   └── run_policy.py           # （计划）加载checkpoint，推理→发送关节角度给执行臂
│
├── dataset/                    # 数据存储（不入git）
│   ├── raw/                    # Windows采集的原始数据
│   │   └── episode_YYYYMMDD_NNN/
│   │       ├── joints.csv      # 执行臂实际角度时序（含采样时间戳）
│   │       ├── telemetry.csv   # 执行臂角速度、电流和负载（开启回读时）
│   │       ├── motion.csv      # 实际发送指令和操控臂输入
│   │       ├── config.json     # 配置快照
│   │       ├── quality.json    # 采集质量
│   │       ├── chest.mp4       # 胸口全景视频
│   │       ├── wrist.mp4       # 腕部视角视频
│   │       ├── chest_frames.csv  # 胸口视频逐帧时间戳
│   │       ├── wrist_frames.csv  # 腕部视频逐帧时间戳
│   │       └── meta.json       # episode元信息（任务标签、时长等）
│   └── lerobot/                # 转换后的LeRobot v3.0数据集
│
├── docs/
│   ├── launcher.md             # 下载、更新、数据位置与故障排查
│   ├── hardware.md             # 硬件接线与舵机编号说明
│   ├── data_format.md          # 数据格式详细说明
│   └── training.md             # 分层架构、环境与模型路线
│
└── README.md                   # 本文件
```

---

## 硬件配置

| 舵机编号 | 所属 | 关节 |
|---------|------|------|
| 1 | 执行臂 | 关节1（肩） |
| 2 | 执行臂 | 关节2 |
| 3 | 执行臂 | 关节3（肘） |
| 4 | 执行臂 | 关节4 |
| 5 | 执行臂 | 关节5（腕） |
| 6 | 执行臂 | 关节6 |
| 7 | 执行臂 | 夹爪 |
| 11 | 操控臂 | 关节1（镜像1） |
| 12 | 操控臂 | 关节2（镜像2） |
| 13 | 操控臂 | 关节3（镜像3） |
| 14 | 操控臂 | 关节4（镜像4） |
| 15 | 操控臂 | 关节5（镜像5） |
| 16 | 操控臂 | 关节6（镜像6） |
| 17 | 操控臂 | 夹爪旋钮（控制执行臂夹爪开合） |

**串口：** 双臂共用一个串口，1Mbps波特率。执行臂和操控臂通过舵机ID区分。

**相机** 默认使用胸口 `chest` 和腕部 `wrist` 两路 USB 相机。录制、预览、质检、转换和回读都按视角名处理。

### 增减相机

只改 [collect/config.yaml](collect/config.yaml) 的 `cameras`，保存并重启采集程序。下面是三摄示例，只用单摄时保留其中一个条目即可。也可以自定义名称，无需保留胸口或腕部。

```yaml
cameras:
  chest:    {device_id: 0, width: 1280, height: 720, fps: 30, rotate_180: true}
  wrist:    {device_id: 1, width: 640, height: 480, fps: 30, rotate_180: true}
  overhead: {device_id: 2, width: 640, height: 480, fps: 30}
```

- 键是稳定的视角名。使用 1 至 64 个字母、汉字、数字、下划线或短横线，纯数字名称需加引号。大小写不同的同名视角、`joints` 和 Windows 保留设备名不可用。每个设备编号为唯一的非负整数，宽高为正偶数，帧率为正整数。采集界面默认自动选档，若要固定某路尺寸，请在该路配置中加 `auto_resolution: false`。各相机可使用不同分辨率和帧率。
- 选择器预填配置中的编号，允许本次临时调整。实际选择会写入轨迹快照。所有配置的视角都必须在线才能录制。仅做无相机模仿时可设 `cameras: {}`，或保持相机关闭。
- 增加 `overhead` 后，RAW 自动增加 `overhead.mp4` 和 `overhead_frames.csv`，LeRobot 自动增加 `observation.images.overhead`。旧轨迹仍按自己的快照转换。一个输出数据集要求视角名集合和同名视角的实际录制分辨率一致，混合配置请用 `--episode` 分批导出，见[转换说明](docs/training.md)。

---

## 数据格式

原始数据以 episode 为单位存储在 `dataset/raw/`，每个 episode 一个目录，命名 `episode_YYYYMMDD_NNN`（当天递增序号）。

采集 v2 在每个完整控制周期同时保存反馈和指令。详见 [数据格式与质量检查](docs/data_format.md)。停止模仿会先停止发送新目标，再保存视频。连续三个周期失败会锁定故障，需检查设备并手动重连。软件停止无法撤销已经发送的运动目标。

`joints.csv` 每行一个**执行臂实际角度**样本（编码器回读，不是指令目标值），按控制周期记录，目标 50 Hz：

```
timestamp, j1, j2, j3, j4, j5, j6, gripper
0.000,     0.23, -0.45, 0.78, ...
0.0201,    ...
```

- `timestamp`：相对 episode 起始时刻的秒数（`time.perf_counter()` 差值），每行是**实际采样时刻**，因此行间距有轻微抖动，不保证严格 1/50s。
- 关节角度单位：**弧度**，由舵机编码器原始值（0-4095）线性映射到关节物理范围。

默认开启执行臂回读。飞特 ST3215 12V 的六个关节和夹爪在读取位置时同步采集**角速度（rad/s）、电流（mA）和负载（%）**，写入同目录的 [`telemetry.csv`](docs/data_format.md#telemetrycsv)。两张表逐行使用相同的时间戳。负载是舵机的相对负载读数，不能直接当作夹持力。关闭回读时仅记录指令和操控臂输入，不生成遥测表。

采集窗口并排显示四项读数。RAW 查看器和训练查看器的关节曲线均可切换位置、角速度、电流和负载。转换时要求完整的遥测表，缺少遥测的录制不能用于训练。网页「数据集转换」可分别勾选角速度、电流和负载，默认全选。LeRobot 保留七维位置和七维动作，[训练输入](docs/training.md#训练输入)按导出内容拼成 7、14、21 或 28 维。标明「过时的，仅用于测试流程」的条目已经写入零值遥测，默认不选，项目训练加载器会排除这些条目。

每个 episode 还有两份逐帧时间戳 sidecar：

```
chest_frames.csv    frame_index,timestamp     # 与 chest.mp4 帧顺序一一对应
wrist_frames.csv    frame_index,timestamp     # 与 wrist.mp4 帧顺序一一对应
```

转换时用 `train/convert/align.py` 按时间戳把视频帧匹配到最近的关节样本，**不要按帧号硬对齐**（相机和关节采样会漂移）。

停止录制后，后台线程会排空控制周期队列、解码核对所有视频并写入 `quality.json`。等待保存完成再开始下一段。失败时保留现场，只有成功的目录才有 `meta.json`。若提示“重试停止”，请先重试，勿直接结束进程。

`meta.json` 示例（节选）：

```json
{
  "episode_id": "episode_20261128_001",
  "task": "pick_place",
  "language": "Pick the red cube and place it on the right",
  "date": "2026-11-28",
  "operator": "operator",
  "duration_sec": 8.5,
  "num_frames": 425,
  "telemetry_file": "telemetry.csv",
  "telemetry_source": "servo",
  "test_only": false,
  "fps": 30,
  "cameras": ["chest", "wrist"],
  "frame_counts": {"chest": 255, "wrist": 254},
  "timestamp_files": {"chest": "chest_frames.csv", "wrist": "wrist_frames.csv"}
}
```

## 开发进度

已实现控制、标定、遥操作、多相机采集、质量检查、单臂数据转换与回读、轨迹验收、任务标注和[统一离线策略评估](docs/policy_evaluation.md)。后续实现通用训练、闭环评估、本地和远程推理以及部署安全控制。旧版 LingBot 配置仅保留作模型适配参考。

## 工作台与开发环境

### SymArm 灵臂共生工作台

使用[启动器](docs/launcher.md)可直接打开工作台。左侧选择功能，右侧设置参数并启动。仅打开工作台不会扫描串口、连接设备或启动本地服务。

**手动从源码运行**时，先在仓库根目录准备采集环境。通过 EXE 或 `SymArm.cmd` 启动的用户可跳过以下命令。

```powershell
# 已安装 uv 时可跳过第一行
pip install uv
uv sync --locked --extra upload
uv run --no-sync python -m collect.ui.workbench
```

| 菜单 | 可用操作 |
|---|---|
| 机械臂控制 | 打开执行臂滑块或操控臂监视器 |
| 示教采集 | 打开相机预览、模仿和录制窗口 |
| 虚拟硬件测试 | 选择 2–30 秒的模拟录制，按需连同转换与回读一起验证 |
| 数据集 | 在同一 WebUI 中回放、标注、分析和转换，桌面工具保留 RAW 编辑和 ZIP 导出 |

**独立上传窗口**　在工作台左下角点「服务器上传」。已安装 uv 的源码用户也可双击 [Upload.cmd](Upload.cmd)。在「上传训练脚本」和「上传数据集」中分别选择来源、填写远端父目录和目录名。先预览清单，再确认上传。两个页签共用 SSH 连接配置，互不代传文件。首次使用、指纹核对和断点续传见[服务器上传说明](docs/upload.md)。

通过 `uv run` 手动启动时，首次使用数据集 WebUI 请先安装[查看器环境](docs/dataset_viewer.md#启动)。完整虚拟测试和网页转换使用[独立转换环境](docs/training.md#安装独立环境)，网页可在确认后安装。未安装时虚拟测试默认仅验证采集。

- **设备**　同一工作台一次只打开一个设备窗口。请在该窗口里停止录制、断开设备并关窗。请勿从其他程序同时操作同一串口。
- **数据**　RAW 路径默认来自 `collect/config.yaml`。切换输入不改变采集保存位置。录制完成后再查看或分析。管理、分析与转换共用查看器，新增录制或更换路径后点「停止查看器」再打开。网页默认用 `output/annotations.json`，切换 RAW 库时请指定独立标注文件，分析自动读取当前标注。
- **虚拟录制**　虚拟测试成功且默认采集目录没有录制时，工作台会自动选中本次正常录制。已有数据或重启后，在「数据集」页点「最近虚拟录制」，可选择最近完成的测试。点「采集目录」切回配置路径。这两个按钮会清空标注路径输入框。虚拟录制默认在本次测试目录内使用 `labels.json` 和 `exports/`，与正式数据隔离。
- **结果**　网页分析报告写入 `output/analytics-<编号>/`，虚拟测试结果写入 `output/virtual-<时间>/`。在服务器上训练时，可通过「上传数据集」发送验证通过的 LeRobot 目录。数据划分、训练统计和[离线评估](docs/policy_evaluation.md)保留独立入口。
- **退出**　关闭浏览器标签页会保留本地服务。停止查看器或退出工作台会等待已提交的分析或转换结束。设备、编辑窗口和虚拟测试仍在运行时，先关窗或等待任务完成。

### 采集窗口独立启动（Windows）

```bash
uv run python -m collect.ui.app
```

录制前，核对左侧各视角的设备编号。设备选项和预览按配置顺序排列，每页最多四路，两侧同步翻页。预览会随窗口缩小，切页和缩放均不影响各路录制及原始分辨率。Windows 采集使用 DirectShow，编号可能和以前不同，请通过预览核对视角。

- **自动**（默认）：直接点“开启相机”。程序按所有视角的总像素从高到低逐组实测，选择首个满足帧率要求的组合。预览上方显示实际尺寸和启动测速结果。检测可取消，等待当前驱动调用返回后释放设备。
- **手动**：可先点“检测分辨率”刷新各路候选列表，再分别选择或输入如 `1280x720` 的尺寸。每路可独立选择手动或自动。手动档保留所选尺寸，同样需要通过帧率检查。若未通过，请改选较低分辨率。要换档或换设备，先关闭相机。
- 选择只对当前会话生效。录制目录的 `config.json` 记录最终分辨率。若自动模式找不到合格组合，程序会提示手动选择。详见[相机检测与测速规则](docs/hardware.md#相机)。

采集界面、操控臂监视器和舵机滑块测试工具启动时会扫描串口。优先使用列表中的配置端口；若配置端口不在列表中，只有一个端口时自动选中，有多个时请手动选择。未发现端口时保留配置值。插拔设备后展开下拉框即可刷新，也可直接输入端口号。扫描不识别机械臂，请核对端口后再点击连接。连接期间端口锁定，选择不会写回配置文件。

摄像头未安装时，可连接串口后点击左侧“开始模仿”。不必开启相机，也不必填写语言指令；保持录制关闭即可只做操控臂到执行臂的实时镜像。只有相机已开启且模仿正在运行时，录制按钮才可用。

**串口联动仿真（默认开启）**

采集界面、操控臂监视器、舵机滑块和直接创建 `FeetechBus` 的脚本，每次成功打开舵机串口都会启动一个独立 MuJoCo 窗口，无需开启相机、模仿或录制。扫描端口不会启动。`bus.close()` 断开时关闭窗口；手动关窗不影响真机，下次连接再打开。

- 默认查找项目旁的 `Arm-Sim`。使用 Git 工作树时，若相邻目录中未找到它，还会在主仓库旁查找。仿真需要其 `model/arm.xml`、网格和已安装 `requirements-sim.txt` 的 `.venv`。其他位置请设置 `collect/config.yaml` 的 `simulation.directory`（相对于配置文件，例如 `../../Arm-Sim`）。启动失败只记录警告，不阻止串口控制。
- 窗口只显示执行臂七个编码器按 `executor_servos.ids` 顺序标定的 J1–J6 和夹爪，不使用操控臂位置或目标指令。首帧前显示 `WAITING`；完整回读显示 `LIVE`；超过 0.25 秒没有新整帧，保留最后姿态并标记 `STALE`。
- 优先复用已有的执行臂整组回读。连续 60 ms 没有整组读取时，在同一总线空闲时补发只读请求（写超时上限 4 ms，单次读写预算 8 ms），不写目标或扭矩。补读同时请求相邻的速度寄存器，仅以帧长区分迟到回复，不使用速度。即使 `recording.read_executor_feedback: false`，仿真仍需要实测回读，不改变录制来源。要关闭窗口和补读，把 `simulation.enabled` 设为 `false` 后重启采集程序。

**单元测试（Windows，不需要硬件）**

```bash
.venv\Scripts\python -m unittest discover -s collect/tests -t collect/tests -v
.venv\Scripts\python -m unittest discover -s train/tests -t train/tests -v
```

**数据转换与验证**

在工作台点「数据集」→「打开数据集 WebUI」→「数据集转换」，勾选 RAW 轨迹、设置帧率和名称。验证通过后默认回放 LeRobot 数据。需要比较原始画面时，点击「并排对照」。首次安装及已有数据集的独立验证见[查看器说明](docs/dataset_viewer.md)。

在[独立环境](docs/training.md)中，从仓库根目录执行以下命令。输出目录必须尚不存在。

```bash
python -m train.convert.to_lerobot --input dataset/raw --dry-run
python -m train.convert.to_lerobot --input dataset/raw --output dataset/lerobot
python -m train.convert.validate --input dataset/raw --dataset dataset/lerobot
```

根项目的 `uv sync --locked --extra upload` 安装采集和上传依赖。完整往返测试需要独立转换环境。
