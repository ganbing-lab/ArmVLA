# 数据格式说明

## 1. 原始数据（raw）

采集后保存在 `dataset/raw/`，每个 episode 一个目录，命名规则（当天递增序号）：

```
episode_YYYYMMDD_NNN/
├── joints.csv          # 执行臂实际关节角度时序（带采样时间戳）
├── chest.mp4           # 胸口全景视频
├── wrist.mp4           # 腕部视角视频
├── chest_frames.csv    # 胸口视频逐帧时间戳
├── wrist_frames.csv    # 腕部视频逐帧时间戳
└── meta.json           # episode元信息
```

### joints.csv

每行一个**执行臂实际角度**样本，约 30Hz：

```
timestamp,j1,j2,j3,j4,j5,j6,gripper
0.0000,1.230000,-0.450000,0.780000,0.120000,-0.330000,1.100000,0.050000
0.0334,1.235000,-0.448000,0.782000,0.121000,-0.329000,1.102000,0.050000
...
```

| 列 | 说明 | 单位 |
|----|------|------|
| timestamp | 相对 episode 起始时刻的时间戳（`time.monotonic()` 差值，非墙钟） | 秒 |
| j1–j6 | 执行臂 6 个关节角度（舵机 1–6） | 弧度 |
| gripper | 夹爪开合（舵机 7） | 弧度（0=全闭，max=全开） |

> **数据来源是执行臂编码器回读值**（present position），不是发出去的指令目标值。舵机跟随滞后、限位截断都如实反映在数据里。
> `recording.read_executor_feedback` 默认为 `true`。设为 `false` 时，CSV 记录操控臂映射出的指令目标，仅供调试。`meta.json` 的 `joint_sample_source` 区分两种来源。

时间戳取每个样本**实际回读完成的时刻**，因此相邻行间隔在 33ms 附近轻微抖动，并不严格等间隔——这是正常的，转换时按时间戳对齐即可。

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

### meta.json

```json
{
  "episode_id": "episode_20261128_001",
  "task": "pick_place",
  "language": "Pick the red cube and place it on the right",
  "date": "2026-11-28",
  "operator": "operator",
  "duration_sec": 8.5,
  "num_frames": 255,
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
- `frame_counts`：两个 MP4 的帧数，与 `num_frames` 一般不相等。保存前会核对视频帧数与时间戳行数，再分别检查两路视频的关节样本覆盖率。最近邻容差为 1.5 个关节采样周期（30 Hz 时为 50 ms），两路覆盖率均须达到 95% 才会生成 `meta.json`。保存校验失败时会保留原始文件供排查，查看器仅列出具有 `meta.json` 的录制。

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
| action | list[float32] × 7 | 与 observation.state 相同（示教动作） |
| episode_index | int64 | episode编号 |
| frame_index | int64 | 帧编号（从0开始） |
| task_index | int64 | 对应 tasks.jsonl 中的任务编号 |

> 采集时每个样本只有一个实际角度序列，`action` 直接取该序列；Lingbot 训练时会根据 `robot_config.yaml` 的 `subtract_state` 自动转成 delta 动作。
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
