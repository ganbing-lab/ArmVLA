# SymArm 灵臂共生

SymArm 灵臂共生是一款面向人机协作的背负式机械臂，旨在成为使用者的“第二双手”，在装配过程中协助递送工具、扶稳零件。

项目围绕三个系统展开。

- **软件系统**记录多视角视频、关节状态和控制指令，为机械臂从人工示教中学习操作提供数据。
- **机械臂系统**通过主从控制让六关节执行臂和夹爪复现操作者的动作。
- **背负系统**的设计重点是适配不同体型，并在机械臂伸展和收回时合理分配肩部与腰部的载荷。

## 背负式单臂机械臂 × Lingbot VLA 训练系统

### 项目背景

本项目开发一套背负式机械臂的示教采集与VLA训练流水线。硬件为单臂6DOF + 夹爪（共7个Feetech舵机），通过同构双臂示教方案收集训练数据，微调 [Lingbot VLA](https://github.com/Robbyant/lingbot-vla) 预训练模型实现自主操控。

**示教方案：** 操控臂（舵机11-17）扭矩关闭，由人手操控；其中11-16号关节一一控制执行臂1-6号，17号作为循环增量旋钮控制7号夹爪开合，每转一圈对应一次夹爪全行程，到达开合限位后继续同向转动不会造成跳变。摄像头安装在执行臂上，录制的是执行臂视角。

**开发环境：** 数据采集在 Windows 端完成，数据转换和模型训练在 Linux 服务器完成。

---

## 目录结构

```
<项目根目录>/
├── collect/                    # 【Windows】数据采集端
│   ├── core/
│   │   ├── servo.py            # Feetech舵机串口通信（读/写/SYNC）
│   │   ├── mirror.py           # 操控臂→执行臂镜像 + 执行臂实际位置回读
│   │   ├── camera.py           # 双相机采集、逐帧时间戳
│   │   └── recorder.py         # episode录制（实际角度 + 视频 + 时间戳）
│   ├── ui/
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
├── train/                      # 【Linux】训练端
│   ├── convert/
│   │   ├── align.py            # 视频帧 ↔ 关节样本的时间戳最近邻匹配
│   │   └── to_lerobot.py       # （待写）原始数据 → LeRobot v3.0
│   ├── configs/
│   │   ├── robot_config.yaml   # Lingbot机器人配置（关节/相机映射）
│   │   └── train_config.yaml   # 训练超参配置（基于real_load20000h.yaml修改）
│   ├── scripts/
│   │   ├── compute_norm.sh     # （计划）计算归一化统计量
│   │   └── train.sh            # （计划）启动训练
│   └── tests/
│       └── test_align.py       # 时间戳对齐测试
│
├── deploy/                     # 【Linux→Windows】部署与推理
│   └── run_policy.py           # （计划）加载checkpoint，推理→发送关节角度给执行臂
│
├── dataset/                    # 数据存储（不入git）
│   ├── raw/                    # Windows采集的原始数据
│   │   └── episode_YYYYMMDD_NNN/
│   │       ├── joints.csv      # 执行臂实际角度时序（含采样时间戳）
│   │       ├── chest.mp4       # 胸口全景视频
│   │       ├── wrist.mp4       # 腕部视角视频
│   │       ├── chest_frames.csv  # 胸口视频逐帧时间戳
│   │       ├── wrist_frames.csv  # 腕部视频逐帧时间戳
│   │       └── meta.json       # episode元信息（任务标签、时长等）
│   └── lerobot/                # 转换后的LeRobot v3.0数据集
│
├── docs/
│   ├── hardware.md             # 硬件接线与舵机编号说明
│   ├── data_format.md          # 数据格式详细说明
│   └── training.md             # Linux端训练流程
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

**相机：** USB相机×2，均安装在执行臂上。
- `camera_chest`：胸口位置，全景俯视视角
- `camera_wrist`：腕部，第一人称操作视角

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

每个 episode 还有两份逐帧时间戳 sidecar：

```
chest_frames.csv    frame_index,timestamp     # 与 chest.mp4 帧顺序一一对应
wrist_frames.csv    frame_index,timestamp     # 与 wrist.mp4 帧顺序一一对应
```

转换时用 `train/convert/align.py` 按时间戳把视频帧匹配到最近的关节样本，**不要按帧号硬对齐**（相机和关节采样会漂移）。

停止录制后，后台线程会排空控制周期队列、解码核对两路视频并写入 `quality.json`。等待保存完成再开始下一段。失败时保留现场，只有成功的目录才有 `meta.json`。若提示“重试停止”，请先重试，勿直接结束进程。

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
  "fps": 30,
  "cameras": ["chest", "wrist"],
  "frame_counts": {"chest": 255, "wrist": 254},
  "timestamp_files": {"chest": "chest_frames.csv", "wrist": "wrist_frames.csv"}
}
```

转换为 LeRobot v3.0 后的配置见 `train/configs/robot_config.yaml`。

---

## 开发路线图

```
Phase 1 ── 采集系统（代码完成，待实机联调）
  [x] 项目结构与文档
  [x] servo.py：舵机读写封装
  [x] mirror.py：操控臂→执行臂实时镜像 + 实际位置回读
  [x] camera.py：双相机采集 + 逐帧时间戳
  [x] recorder.py：episode录制与存储（实际角度）
  [x] config.yaml：硬件配置文件
  [x] app.py：采集控制界面
  [x] tests/：无硬件单元测试
  [ ] 实机联调（串口/舵机方向与零位/相机设备号）

Phase 2 ── 数据转换
  [x] align.py：视频帧 ↔ 关节样本时间戳匹配
  [x] robot_config.yaml：Lingbot机器人配置
  [ ] to_lerobot.py：raw → LeRobot v3.0
  [ ] 验证数据格式可被Lingbot正确加载

Phase 3 ── 模型训练
  [ ] 计算归一化统计量
  [ ] 微调Lingbot VLA-4B
  [ ] 评估checkpoint质量

Phase 4 ── 部署闭环
  [ ] run_policy.py：推理→控制
  [ ] 实机测试与迭代
```

---

## 快速开始

### 用 Skydive 操作机械臂

在 `Arm-Skydive` 目录（`skydive-control` 分支）启动操作台。用「末端控制 · IK」移动或旋转夹爪，用「关节调试」单独点动关节。默认进入演练模式，自动打开独立的 Arm-Sim MuJoCo 窗口。窗口标注 `Skydive preview`，跟随虚拟编码器显示 IK、单关节和夹爪的姿态。演练按指令即时更新姿态，不模拟负载与接触。

```powershell
uv sync
uv run python -m collect.ui.skydive
```

真机模式连接串口后自动打开 MuJoCo 窗口，标注 `Executor encoders`，显示七个舵机的实测姿态。两种模式都使用 `collect/config.yaml` 的 `simulation.enabled` 和 `simulation.directory`，默认查找 同级的 `Arm-Sim`。关闭操作台或断开串口时，联动窗口随之关闭。操作台启动后即可使用，无需训练数据或 VLA checkpoint。

```powershell
uv run python -m collect.ui.skydive --hardware
# 可选：--config ./config/arm.yaml
```

1. 固定机械臂底座，将工作区清空。核对配置文件里的 `servo_calibration`、夹爪方向与相机旋转。编码器限位要使用这台实机的标定值。
2. 关闭占用同一串口或相机的采集工具。在操作台连接执行臂串口，选择胸口和腕部相机编号并打开相机。先确认两路画面与标签相符。
3. 点击「启用移动」，在「关节调试」页用 1° 步进核对 J1–J6 方向和夹爪开合。切到「末端控制 · IK」，先用 2 mm 核对前后、左右、上下。
4. 让 Skydive 查看和点击操作台。例如「用胸口画面判断方向，用腕部画面检查距离。以 5 mm 步长将夹爪移到红色方块上方，接近时改用 2 mm。每步等画面更新，目标看不清时暂停。」

#### 末端控制

- 平移步长可选 2、5、10、30 mm。坐标原点在肩部，基座 +X 向前、+Y 向左、+Z 向上。平移目标保持当前夹爪朝向。摄像头画面方向可能与基座方向不同。
- 旋转步长可选 1°、2°、5°。滚转、俯仰和偏航绕夹爪自身的前、左、上轴按右手定则旋转，目标保持爪尖参考点位置。顶部显示由编码器估算的毫米坐标和相对基座的 ZYX 欧拉角，依次标出滚转、俯仰、偏航。
- 每次点击都用最新实测关节角求解。程序按 `servo_calibration` 限位，单次求解限定每个关节变化在 12° 内。编码器量化后的模型误差须在 0.8 mm 和 0.25° 内。求解失败时可减小步长或切到关节调试页调整姿态。
- 程序用一条同步写指令下发六轴目标，按各自行程分配速度。平移和旋转约束作用于终点，途中按关节运动，未做直线路径规划或碰撞检测。六轴动作结束后可继续点动，超时则按六轴实测位置结束本步。夹爪可独立操作，关节调试页仍支持不同关节并行点动。

`collect/core/arm_kinematics.urdf` 来自 `Arm-Sim/model/arm.urdf`，只保留连杆和关节。模型已有 J1、J5、J6 方向修正和 J6 零位校正，J2 的编码器反向由标定模块处理。运行操作台只需本项目环境。`collect/config.yaml` 的 `skydive_ik.tcp_mm` 定义从 J6 原点沿工具前、左、上三轴到闭合爪尖参考点的偏移，初值 `[105.0, -0.46, -7.69]` mm 取自模型估计。参考点固定在夹爪上，开合时保持同一参考点。实机请核对零位、轴向和该偏移。

「暂停移动」或 `Esc` 会锁住新的移动操作。程序会尝试用各自的实测位置同时覆盖所有正在执行的目标，扭矩保持。画面停更或夹爪闭合超时会自动暂停，检查画面后需再次启用。串口故障可能导致已发目标无法撤销。「释放扭矩」可能使机械臂下落，操作前先支撑机械臂。软件暂停和扭矩按钮都不能替代硬件断电。

**安装依赖（uv）**

```bash
# 安装 uv（如果没有）
pip install uv

# 在项目根目录执行
uv sync          # 自动创建 .venv 并安装依赖
```

**采集端（Windows）**

```bash
# 在项目根目录执行
uv run python -m collect.ui.app
```

录制前，在左侧分别选择胸口和腕部的相机设备编号（如 `1` 和 `2`），再点“开启相机”。两路预览会并排显示；编号和实际设备的对应关系由当前电脑决定，请确认画面对应正确的视角。相机在后台连接，界面连接期间仍可响应；需要换设备时，先点“关闭相机”，再重新选择。

采集界面、操控臂监视器和舵机滑块测试工具启动时会扫描串口。优先使用列表中的配置端口；若配置端口不在列表中，只有一个端口时自动选中，有多个时请手动选择。未发现端口时保留配置值。插拔设备后展开下拉框即可刷新，也可直接输入端口号。扫描不识别机械臂，请核对端口后再点击连接。连接期间端口锁定，选择不会写回配置文件。

摄像头未安装时，可连接串口后点击左侧“开始模仿”。不必开启相机，也不必填写语言指令；保持录制关闭即可只做操控臂到执行臂的实时镜像。只有相机已开启且模仿正在运行时，录制按钮才可用。

**串口联动仿真（默认开启）**

采集界面、操控臂监视器、舵机滑块和直接创建 `FeetechBus` 的脚本，每次成功打开舵机串口都会启动一个独立 MuJoCo 窗口，无需开启相机、模仿或录制。扫描端口不会启动。`bus.close()` 断开时关闭窗口；手动关窗不影响真机，下次连接再打开。

- 默认查找项目旁的 `Arm-Sim`。使用 Git 工作树时，若相邻目录中未找到它，还会在主仓库旁查找。仿真需要其 `model/arm.xml`、网格和已安装 `requirements-sim.txt` 的 `.venv`。其他位置请设置 `collect/config.yaml` 的 `simulation.directory`（相对于配置文件，例如 `../../Arm-Sim`）。启动失败只记录警告，不阻止串口控制。
- 窗口只显示执行臂七个编码器按 `executor_servos.ids` 顺序标定的 J1–J6 和夹爪，不使用操控臂位置或目标指令。首帧前显示 `WAITING`；完整回读显示 `LIVE`；超过 0.25 秒没有新整帧，保留最后姿态并标记 `STALE`。
- 优先复用已有的执行臂整组回读。连续 60 ms 没有整组读取时，在同一总线空闲时补发只读请求（写超时上限 4 ms，单次读写预算 8 ms），不写目标或扭矩。补读同时请求相邻的速度寄存器，仅以帧长区分迟到回复，不使用速度。即使 `recording.read_executor_feedback: false`，仿真仍需要实测回读，不改变录制来源。要关闭窗口和补读，把 `simulation.enabled` 设为 `false` 后重启采集程序。

**单元测试（Windows，不需要硬件）**

```bash
# 在项目根目录执行
.venv\Scripts\python -m unittest discover -s collect/tests -t collect/tests -v
.venv\Scripts\python -m unittest discover -s train/tests -t train/tests -v
```

**转换数据（Linux）**

```bash
cd train
# 计划接口，尚未实现
python convert/to_lerobot.py --input ../dataset/raw --output ../dataset/lerobot
```

**训练（Linux）**

```bash
# 计划接口，尚未实现
bash scripts/train.sh
```

---

## 依赖

采集端（Windows）：`pyserial`、`opencv-python`、`numpy`

训练端（Linux）：参考 [Lingbot VLA 安装文档](https://github.com/Robbyant/lingbot-vla)，Python 3.12、PyTorch 2.8、CUDA 12.8
