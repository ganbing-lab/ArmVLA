# 数据格式说明

## 1. 原始数据（raw）

采集后保存在 `dataset/raw/`，每个 episode 一个目录，命名规则：

```
episode_YYYYMMDD_NNN/
├── joints.csv      # 执行臂关节角度时序
├── chest.mp4       # 胸口全景视频
├── wrist.mp4       # 腕部视角视频
└── meta.json       # episode元信息
```

### joints.csv

每行一帧，采样率 30Hz，与视频帧对齐：

```
timestamp,j1,j2,j3,j4,j5,j6,gripper
0.000,1.230,-0.450,0.780,0.120,-0.330,1.100,0.050
0.033,1.235,-0.448,0.782,0.121,-0.329,1.102,0.050
...
```

| 列 | 说明 | 单位 |
|----|------|------|
| timestamp | 相对于episode起始的时间 | 秒 |
| j1–j6 | 执行臂6个关节角度（舵机1-6） | 弧度 |
| gripper | 夹爪开合（舵机7） | 弧度（0=全闭，max=全开） |

> `j1–j6` 和 `gripper` 均为执行臂实际角度，来自舵机编码器读数换算。操控臂角度不录制（仅用于实时镜像控制）。

### meta.json

```json
{
  "episode_id": "episode_20261128_001",
  "task": "pick_place",
  "language": "Pick the red cube and place it on the right",
  "date": "2026-11-28",
  "operator": "ran",
  "duration_sec": 8.5,
  "num_frames": 255,
  "fps": 30,
  "cameras": ["chest", "wrist"],
  "notes": ""
}
```

---

## 2. LeRobot v3.0 格式（lerobot）

原始数据经 `train/convert/to_lerobot.py` 转换后保存在 `dataset/lerobot/`，直接供 Lingbot VLA 训练使用。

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

每行对应一帧（30Hz），列定义：

| 列名 | 类型 | 说明 |
|------|------|------|
| timestamp | float32 | episode内时间戳（秒） |
| observation.state | list[float32] × 7 | [j1,j2,j3,j4,j5,j6,gripper]，弧度 |
| action | list[float32] × 7 | 与 observation.state 相同（执行臂的target状态） |
| episode_index | int64 | episode编号 |
| frame_index | int64 | 帧编号（从0开始） |
| task_index | int64 | 对应 tasks.jsonl 中的任务编号 |

> `action` 在采集时与 `observation.state` 相同（执行臂的真实关节角度即为示教动作）。Lingbot训练时会根据 robot_config.yaml 的 `subtract_state` 设置自动转为delta。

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
