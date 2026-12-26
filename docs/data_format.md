# 数据格式说明

## 1. 原始数据（raw）

采集后保存在 `dataset/raw/`，每个 episode 一个目录，命名规则（当天递增序号）：

```
episode_YYYYMMDD_NNN/
├── joints.csv          # 执行臂实际关节角度时序（带采样时间戳）
├── motion.csv          # 控制周期的指令、操控臂输入及时间戳
├── config.json         # 采集配置快照
├── quality.json        # 验收结果或失败原因
├── chest.mp4           # 胸口全景视频
├── wrist.mp4           # 腕部视角视频
├── chest_frames.csv    # 胸口视频逐帧时间戳
├── wrist_frames.csv    # 腕部视频逐帧时间戳
└── meta.json           # 仅验收成功时发布
```

### v2 原始数据与验收

- motion.csv 与 joints.csv 逐行对应。首列是共同的周期时间。随后依次为指令写入完成时间、按执行臂关节名排列的七个目标角度、操控臂读取完成时间、按操控臂 ID 排列的原始标定角度。目标已过限位和编码器量化。夹爪实际值与目标值分别在两份表中，旋钮角度不等同夹爪开度。
- 队列最多缓存 4096 个完整周期，满时进入故障。缺少输入或回读的周期无法形成配对，不补造数据。关闭回读时首列使用指令时刻。
- config.json 保存本次使用的串口、设备编号、启动时核验的实际分辨率、标定、夹爪和质量阈值。设备编号并非相机序列号。按配置文件的 SHA-256 归档，meta.json 另记软件版本和 Git 提交，无法读取时为 null。
- quality.json 记录验收结果。默认每路至少两个样本，首尾与内部间隔上限 250 ms，视频平均帧率至少为标称的 80%，三路交集加一帧容差至少覆盖录制时长的 85%。相邻反馈及指令变化默认不超过 0.8 rad。旧数据无标定时仅做 ±2π 粗筛。阈值需按实机评估。按每台相机的配置帧率计算帧率门槛和匹配容差。后台逐帧解码核对 MP4，避免只依赖容器声明的帧数。启动、回滚和保存都在后台执行。启动或收尾失败时保留已经创建的文件并尽量写入首发原因 `reason` 和清理异常 `secondary_errors`；磁盘不可写时报告也可能缺失。仅成功时最后发布 meta.json。
- `quality.json.training_rows` 为按 `recording.fps` 可生成的候选行数。零行可以作为原始记录留存，但 `meta.json.training_candidate` 为 false。有效原始记录不代表可以直接训练。
- 相机时间为程序收到图像的时刻。做实机标定时让两路都看到夹爪，重复开合，分别对照图像中过中点的时刻与反馈过中点的插值时刻，按方向、设备和分辨率记录偏差中位数与离散度。测量前不做固定补偿，保留原始时间。

### joints.csv

每行一个**执行臂实际角度**样本，按控制周期，默认目标 50 Hz：

```
timestamp,j1,j2,j3,j4,j5,j6,gripper
0.0000,0.230000,-0.450000,0.780000,0.120000,-0.330000,1.100000,0.050000
0.0200,0.235000,-0.448000,0.782000,0.121000,-0.329000,1.102000,0.050000
...
```

| 列 | 说明 | 单位 |
|----|------|------|
| timestamp | 相对 episode 起始时刻的时间戳（`time.perf_counter()` 差值，非墙钟） | 秒 |
| j1–j6 | 执行臂 6 个关节角度（舵机 1–6） | 弧度 |
| gripper | 夹爪开合（舵机 7） | 弧度（0=全闭，max=全开） |

> **数据来源是执行臂编码器回读值**（present position），不是发出去的指令目标值。舵机跟随滞后、限位截断都如实反映在数据里。
> `recording.read_executor_feedback` 默认为 `true`。设为 `false` 时，CSV 记录操控臂映射出的指令目标，仅供调试。`meta.json` 的 `joint_sample_source` 区分两种来源。

时间戳取每个样本**实际回读完成的时刻**，因此相邻行间隔在 20ms 附近轻微抖动，并不严格等间隔——这是正常的，转换时按时间戳对齐即可。

### 逐帧时间戳 sidecar

相机线程写 mp4 的同时，把每一帧的时间戳写进 sidecar（与 mp4 帧顺序一一对应）：

```
frame_index,timestamp
0,0.000000
1,0.033412
2,0.066845
...
```

- `timestamp` 与 `joints.csv` 使用同一时钟、同一零点（episode 起始时刻）。
- 相机实际帧率通常不是精确 30fps，还会偶发丢帧，所以**不能**用「第 i 帧 ↔ 第 i 行」的方式对齐。
- mp4 仍按配置的标称帧率写入，容器时长与实际时间可能有偏差；对齐一律以 sidecar 时间戳为准。

### meta.json（节选）

```json
{
  "episode_id": "episode_20261128_001",
  "task": "pick_place",
  "language": "Pick the red cube and place it on the right",
  "date": "2026-11-28",
  "operator": "operator",
  "duration_sec": 8.5,
  "num_frames": 425,
  "joint_sample_source": "encoder",
  "fps": 30,
  "cameras": ["chest", "wrist"],
  "frame_counts": {"chest": 255, "wrist": 254},
  "timestamp_files": {"chest": "chest_frames.csv", "wrist": "wrist_frames.csv"},
  "notes": ""
}
```

- `num_frames`：`joints.csv` 的样本行数
- `joint_sample_source`：`encoder` 表示实际编码器回读，`command` 表示调试用指令目标
- `duration_sec`：最后一个关节样本的时间戳（不是墙钟时长）
- `frame_counts`：两个 MP4 的帧数，与 `num_frames` 一般不相等。保存前会核对视频帧数与时间戳行数，再分别检查两路视频的关节样本覆盖率。最近邻容差为 1.5 个标称视频帧周期（30 Hz 时为 50 ms），两路覆盖率均须达到 95% 才会生成 `meta.json`。保存校验失败时会保留原始文件供排查，查看器仅列出具有 `meta.json` 的录制。

### 时间对齐（转换时必读）

`train/convert/align.py` 提供按时间戳的最近邻匹配：

```python
import os
from train.convert.align import load_joint_table, load_frame_timestamps, nearest_indices, coverage

joint_ts, joints = load_joint_table(ep_dir)
cam_ts = load_frame_timestamps(os.path.join(ep_dir, 'chest_frames.csv'))

# 容差取 1.5 个采样周期（约 0.05s @30Hz）
idx = nearest_indices(cam_ts, joint_ts, tolerance=1.5 / 30)
hit, total, ratio = coverage(cam_ts, joint_ts, tolerance=1.5 / 30)
```

- 返回 `None` 的帧表示容差内没有关节样本（通常是录制首尾或关节读取失败），转换时丢弃该帧或做插值。
- 建议转换脚本对每个 episode 打印 `coverage`，匹配率明显偏低（如 <95%）时报警，说明相机/串口卡顿或时间戳异常。

---

## 2. LeRobot v3.0 格式（lerobot）

原始数据经 `train/convert/to_lerobot.py`（待实现）转换后保存在 `dataset/lerobot/`，直接供 Lingbot VLA 训练使用。

```
lerobot/
├── meta/
│   ├── info.json          # 数据集全局描述
│   ├── episodes.jsonl     # 每个episode的元信息（一行一条）
│   └── tasks.jsonl        # 任务列表（language instruction去重）
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet
│       ├── episode_000001.parquet
│       └── ...
└── videos/
    └── chunk-000/
        ├── observation.images.camera_chest_episode_000000.mp4
        ├── observation.images.camera_wrist_episode_000000.mp4
        └── ...
```

### parquet 列结构

每行对应一帧（约 30Hz），列定义：

| 列名 | 类型 | 说明 |
|------|------|------|
| timestamp | float32 | episode内时间戳（秒） |
| observation.state | list[float32] × 7 | [j1,j2,j3,j4,j5,j6,gripper]，执行臂实际角度（弧度） |
| action | list[float32] × 7 | 下一采样时刻附近的执行臂绝对指令目标（弧度） |
| episode_index | int64 | episode编号 |
| frame_index | int64 | 帧编号（从0开始） |
| task_index | int64 | 对应 tasks.jsonl 中的任务编号 |

调用 `train.convert.align.training_rows(ep_dir)` 可从 v2 数据生成候选样本。默认沿用 `meta.json.fps`（默认配置 30 Hz）；显式传 `fps` 可以对已通过候选检查的数据重新采样，但不绕过候选资格，无可用行时抛出 `ValueError`。每个网格时刻 t 取最近的两路画面与实际反馈，动作取 t + 1/fps 附近的下发目标。每路容差为半个网格周期，动作时间必须晚于反馈时间。缺匹配就跳过，不外推。旧版和关闭反馈的调试录制不能进入此路径。

这里返回绝对目标，保留夹爪角度。静态核对 Robbyant/lingbot-vla（非 v2）公开 main 源码：[VLADataset.get_delta_timestamps](https://github.com/Robbyant/lingbot-vla/blob/main/lingbotvla/data/vla_data/base_dataset.py) 从当前行开始取动作块，[FeatureTransform.apply](https://github.com/Robbyant/lingbot-vla/blob/main/lingbotvla/data/vla_data/utils.py) 在归一化前对开启 `subtract_state` 的特征减一次当前状态。按本项目配置，转换端不再减状态、不再平移动作，前六维由加载器计算增量，夹爪保留绝对值。网格缺行时转换器应分段，不可把间断的行拼成等间距动作块。实际训练前仍须固定依赖版本，用非静止序列联调索引、归一化与逆变换。
> 图像列用 `align.py` 的匹配结果从视频里取帧，取不到（返回 None）的帧跳过，不能回退到按索引对齐。

### robot_config.yaml 映射

```yaml
states:
  - observation.state.arm.position:
      origin_keys:
        - observation.state:
            start: 0
            end: 6          # j1–j6

  - observation.state.effector.position:
      origin_keys:
        - observation.state:
            start: 6
            end: 7          # gripper

actions:
  - action.arm.position:
      origin_keys:
        - action:
            start: 0
            end: 6
      subtract_state: True  # 真实机器人用delta动作

  - action.effector.position:
      origin_keys:
        - action:
            start: 6
            end: 7
      subtract_state: False  # 夹爪用绝对值

images:
  - observation.images.camera_chest:
      origin_keys: observation.images.camera_chest
  - observation.images.camera_wrist:
      origin_keys: observation.images.camera_wrist
```

对应训练配置中：

```yaml
data:
  joints:
    - arm.position: 8        # >= 6，留headroom
    - effector.position: 1
  cameras:
    - camera_chest
    - camera_wrist
```

---

## 3. 数据量目标

根据 Lingbot 官方实验（80条即可超越π0.5用130条的效果），建议每个任务收集：

| 阶段 | episode数 | 说明 |
|------|----------|------|
| 冒烟测试 | 10–20 | 验证采集→训练→部署流程打通 |
| 单任务正式训练 | 80–130 | 一个任务达到可用效果 |
| 多任务扩展 | 80–130 × 任务数 | 逐任务扩展 |
