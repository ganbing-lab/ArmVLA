# 数据格式说明

## 1. 原始数据（raw）

每个启用的视角都产生一对 `<name>.mp4` 和 `<name>_frames.csv`。视角来自[相机配置](../README.md#增减相机)，下文目录和 JSON 使用默认双摄举例。相机顺序取自录制时的 `meta.json.cameras`，视角名必须与当时的配置快照、帧数表和文件映射完全对应。

采集后保存在 `dataset/raw/`，每个 episode 一个目录，命名规则（当天递增序号）：

```
episode_YYYYMMDD_NNN/
├── joints.csv          # 执行臂实际关节角度时序（带采样时间戳）
├── telemetry.csv       # 开启回读时，执行臂各关节的角速度、电流和负载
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
- config.json 保存本次使用的串口、设备编号、各路启动时核验的实际分辨率、标定、夹爪和质量阈值。设备编号并非相机序列号。按配置文件的 SHA-256 归档，meta.json 另记软件版本和 Git 提交，无法读取时为 null。
- quality.json 记录验收结果。默认每路至少两个样本，首尾与内部间隔上限 250 ms，视频平均帧率至少为标称的 80%，关节与所有相机的时间交集加一帧容差至少覆盖录制时长的 85%。相邻反馈及指令变化默认不超过 0.8 rad。旧数据无标定时仅做 ±2π 粗筛。阈值需按实机评估。按每台相机的配置帧率计算帧率门槛和匹配容差。后台逐帧解码核对 MP4，避免只依赖容器声明的帧数。启动、回滚和保存都在后台执行。启动或收尾失败时保留已经创建的文件并尽量写入首发原因 `reason` 和清理异常 `secondary_errors`；磁盘不可写时报告也可能缺失。仅成功时最后发布 meta.json。
- `quality.json.training_rows` 为按 `recording.fps` 可生成的候选行数。零行可以作为原始记录留存，但 `meta.json.training_candidate` 为 false。有效原始记录不代表可以直接训练。
- 相机时间为程序收到图像的时刻。做实机标定时让待测视角看到夹爪，重复开合，分别对照图像中过中点的时刻与反馈过中点的插值时刻，按方向、设备和分辨率记录偏差中位数与离散度。测量前不做固定补偿，保留原始时间。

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

### telemetry.csv

开启执行臂回读时，采集程序用一次同步读请求取飞特 ST3215 12V 每台舵机的地址 56 至 70。位置和三项遥测取自同一回复。任一舵机缺少有效回复就跳过整个周期，不沿用旧值。保存前校验表头、行数、有限值及与 `joints.csv` 逐行相同的时间戳。

首列为 `timestamp`（秒）。其余 21 列按 `executor_servos.joint_names` 排列，每个关节连续三列，默认从 `j1` 到 `gripper`。以下以第一个关节为例。

| 列 | 单位 | 来源与方向 |
|----|------|-----------|
| `j1_velocity_rad_s` | rad/s | 地址 58 的实测速度（步/秒），按位置标定的 `range_rad / range_enc` 换算，应用 `reverse`，与关节角度正方向一致 |
| `j1_current_ma` | mA | 地址 69 的电流，每计数 6.5 mA，保留舵机符号 |
| `j1_load_pct` | % | 地址 60 的相对负载，每计数 0.1 个百分点，保留舵机方向。不能直接换算成力矩或夹持力 |

[寄存器表](https://github.com/commanderfun/STS3215/blob/main/REGISTER_REFERENCE.md)和 [SMS_STS 解码实现](https://github.com/Robot-Maker-SAS/FeetechServo/blob/main/SMS_STS.cpp)中的双字节值按小端读取。速度、电流用第 15 位表示符号，负载用第 10 位（从 0 编号）。更换型号或固件时请核对单位和符号。

`meta.json.telemetry_file` 指向此表。关闭回读时为 `null`，仅供调试。开启回读时 `quality.json.telemetry_count` 记录已核验的遥测行数。训练查看器和转换器要求完整遥测，文件缺失、表头或时间戳不匹配、非有限值和行数异常均会报错。

`meta.json.display_name` 用于条目显示，`episode_id` 仍是与目录、标注和来源映射关联的稳定 ID。新录制使用 `telemetry_source=servo`，每次成功录制生成独立的 `recording_id`，并保留在来源映射和新标注中。旧版录制可无此字段。标为「过时的，仅用于测试流程」的条目使用 `test_only=true` 和 `telemetry_source=zero_fill`，三组补零值已写入原始 CSV，仅用于验证流程。读取时不会自动生成缺失的遥测。训练候选数表示时间对齐可行，正式训练还须排除测试片段。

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
  "telemetry_file": "telemetry.csv",
  "telemetry_source": "servo",
  "display_name": "episode_20261128_001",
  "test_only": false,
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
- `frame_counts`：各路 MP4 的帧数，与 `num_frames` 一般不相等。保存前会核对视频帧数与时间戳行数，再逐路检查视频的关节样本覆盖率。最近邻容差为 1.5 个标称视频帧周期（30 Hz 时为 50 ms），每路覆盖率均须达到 95% 才会生成 `meta.json`。保存校验失败时会保留原始文件供排查，查看器仅列出具有 `meta.json` 的录制。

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

这是单路覆盖率诊断。转换器使用下面的多路网格，原始 MP4 的帧序号只用于从对应相机取图。

## 2. LeRobotDataset v3.0

[官方格式](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)按分片存储。由 LeRobot 写入 `meta/info.json`、`meta/stats.json`、`meta/tasks.parquet`、`meta/episodes/`，离线转换器按其特征表和路径模板写入 `data/` 和 `videos/`。多段轨迹可共享 Parquet 和 MP4，读取边界以元数据为准。转换工具另写 `source_map.json`，验证工具依赖它追溯 RAW。

| 官方读取键 | 类型与语义 |
|---|---|
| `observation.state` | float32[7]，第 t 秒附近的 joints.csv 编码器反馈，rad |
| `observation.velocity` | float32[7]，位置同一行的关节角速度，rad/s |
| `observation.current` | float32[7]，位置同一行的舵机电流，mA |
| `observation.load` | float32[7]，位置同一行的相对负载，% |
| `action` | float32[7]，第 t + 1/fps 秒附近的 motion.csv 中七列 command_* 绝对目标，rad |
| `observation.images.<name>` | 每路一个 RGB 特征，按名称匹配，读取为 [3,H,W]，以下两行为示例，实际尺寸由本次选档决定 |
| `observation.images.chest` | RGB，示例 1280×720，读取为 [3,720,1280] |
| `observation.images.wrist` | RGB，示例 640×480，读取为 [3,480,640] |
| `task` 与 `task_index` | 从 meta.language 原样得到非空中英文文本，官方按文本去重，整数索引查表 |
| `timestamp` | float32 秒，每个输出段从 0 开始，值为 frame_index / fps |
| `episode_index`、`frame_index`、`index` | int64，分别为输出段号、段内行号、全局行号，从 0 开始 |

位置、动作与相机始终导出。角速度、电流和负载可以分别取消，默认全选。只有选中的观测才会写入特征表、Parquet 和统计量。`source_map.json.telemetry_units` 仅包含导出的遥测及单位，空对象表示只导出位置观测。每个片段保留源条目 `display_name` 和 `test_only`。

所有观测和动作的关节同序，当前为 j1、j2、j3、j4、j5、j6、gripper。列名来自快照，整批关节必须同名同序，相机名集合一致且同名视角的分辨率一致。相机按录制方向原尺寸解码为 RGB24，H.264 / yuv420p 有损编码，官方默认返回 [0,1] 浮点 CHW。保留绝对目标和真实夹爪角度，模型端负责归一化、相对动作、图像缩放和维度补齐。

### 从 RAW 到连续片段

1. 只接受 v2、encoder、训练候选且质量有效的记录。核对配置快照 SHA-256、列名、有限值、标定范围和相邻跳变。按周期时间关联 joints.csv、telemetry.csv 和 motion.csv，确保操控臂采样 ≤ 命令写完 ≤ 反馈时刻，并检查周期次序。操控臂角度和未来实测反馈都不能充当动作标签。
2. 用原录制阈值重新运行 `inspect_streams`，检查覆盖率、首尾、最大间隔、平均帧率和交集。核对录制频率下的候选数，每路 MP4 都须完整解码，分辨率和帧数与快照、逐帧表及元数据一致。超出录制质量阈值的断点使该条不合格。
3. `train.convert.align.training_rows` 和转换器共享 `training_indices`。从关节与所有视频起点的最大值开始，每步 1/fps 秒，终点不超过任一相机末帧及末条指令减一步。状态与各路图像独立匹配 t，按 command_timestamp 匹配 t + 1/fps，最近邻容差各为半步。动作必须晚于反馈。无匹配则跳过，禁止插值和外推。单独调用 training_rows 默认采用录制帧率，转换命令默认 20 Hz。
4. 即使采集合格，重采样也可能缺行。任何不相邻网格分成不同输出 episode，保留单行段。每段重置时钟和帧号。动作块从当前行开始，边界外的填充值由 `action_is_pad` 标识，训练损失要屏蔽这些位置。

### 追溯和标注

`source_map.json` 保存本体标识、关节名、遥测单位 `telemetry_units`、图像尺寸、采样频率、每条源记录的流质量统计和输出段列表。每项记录源目录、段序号、目标 episode、帧数、快照摘要、任务、结果和首末 RAW 网格时间。可按 grid_start + frame_index / fps 还原源网格时刻，结合原始时间戳重建被选中的指令、回读和帧号。请保持 RAW 不变。新导出使用本地标识 `local/armvla`，默认本体类型为 `single_arm_7d`。如无 `source_map.json`，查看器和验证器会读取根目录中唯一符合来源映射结构的 JSON。存在多份时，需将正确的一份命名为 `source_map.json`。

`quality.valid` 表示采集通过，`training_candidate` 表示具备候选样本。任务是否完成单独记录。没有显式标注或值为 null 时为 `unknown`。兼容可选的布尔 `meta.success`，分别映射为 `success` 和 `failure`。三种结果都可导出，训练前另行决定筛选策略。未来可按源 ID 和 RAW 秒数另存子任务区间、人工复核和安装版本，无须重写原录制。
