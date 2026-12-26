# RAW v2 → LeRobotDataset v3.0 实测报告

2026-12-26 在 Windows x64 的独立任务工作树执行，基线 `3ef75dd`。原件只读，输出 `dataset/orca20` 留在任务工作树，不纳入 Git。未上传数据、连接机械臂、加载模型或训练。

## 20 Hz 实际结果

| 源 episode | 控制周期 | 胸口 / 腕部实际解码帧 | 输出编号 | 样本 | 指令与下一网格最大偏差 | 任务索引 |
|---|---:|---:|---:|---:|---:|---:|
| episode_20261220_001 | 1912 | 1166 / 1165 | 0 | 776 | 10.67 ms | 0 |
| episode_20261220_002 | 2121 | 1293 / 1293 | 1 | 860 | 10.48 ms | 1 |
| episode_20261220_003 | 1776 | 1083 / 1083 | 2 | 721 | 10.44 ms | 1 |

- 三条均通过 RAW 质量和候选检查，两路相机相对关节样本的覆盖率均为 100%。按原快照重算覆盖率，30 Hz 的最近邻容差为 50 ms。重采样时采用更严格的 25 ms 容差。共 2357 行，网格断点 0，输出 3 段，和修改前的 `training_rows(..., 20)` 一致。
- 任务 0 为「夹起螺丝刀」，任务 1 为「把螺丝刀放进盒子里」。三条均无明确结果，`outcome=unknown`。不能从该报告推断任务成功率或适合训练的示教比例。
- 官方 LeRobot 0.7.1、PyTorch 2.9.1+cpu、PyAV 15.1.0，CPython 3.13.9。使用 `LeRobotDataset` 和 `DataLoader(batch_size=4, num_workers=0)` 三次全量回读，核验 590 批次/遍，任务表、时间戳、全局索引、段号和段内索引均匹配。
- 每行七维 float32 状态和动作均与 RAW 相符。另用 NumPy 对原始时间数组逐行求最小绝对时间差，直接和 PyArrow 读取的 Parquet 比较，全部与 float32 转换后的实测值和下发目标一致。实际下发时刻比匹配到的编码器反馈晚 36.4022 至 61.2057 ms。50 ms 指网格步长，两次独立最近邻匹配仍有采样抖动。
- 逐行读取前一、当前、后一动作，核对内容和 `action_is_pad`。段首和段尾重复本段边界值并标为填充，未混入相邻轨迹动作。
- 胸口和腕部张量分别为 [3,720,1280] 和 [3,480,640]。全部 4714 张解码图像检查范围与尺寸，每隔 4 个像素按横纵网格对比对应源帧 RGB。按 0–255 计，最大单帧平均绝对误差为 2.018 和 2.481 以内，验收阈值为 12。H.264 重编码有损，不能替代原件。
- 官方全局统计中两组关节向量计数均为 2357。重算每维最小、最大、均值和标准差通过。相机统计为三通道，检查计数、有限性、范围与均值关系。流式编码按空间采样像素统计，图像 count 不等于视频帧数。

## 复核方式

先按[环境说明](training.md)设置隔离环境、离线变量和缓存。以下是等价复现命令，已有数据集可直接运行验证命令。重新导出需要新目录。

```powershell
$raw = "E:/ORCA/Arm/dataset/raw"
python -m train.convert.to_lerobot --input $raw --dry-run
python -m train.convert.to_lerobot --input $raw --output dataset/orca20 --fps 20
python -m train.convert.validate --input $raw --dataset dataset/orca20
python -m unittest discover -s train/tests -t train/tests -v
```

- 转换环境中 26 项测试全部通过。合成数据覆盖中英文、不同频率、缺行分段、单帧片段、视频损坏、文件缺失、非有限值、错位、来源、门槛、快照和输出保护。额外的 30 Hz 短段测试曾发现 H.264 重排引发解码时间戳冲突，含单帧段的批次关闭 B 帧后通过。
- 在原采集解释器中执行 `python -B -m unittest discover -s collect/tests -t collect/tests`，105 项通过。采集解释器运行训练侧测试时 15 项通过，跳过的 11 项依赖 LeRobot，均在隔离转换环境运行通过。
- `uv pip check` 和 Windows 锁定版本安装预演通过。Linux x86_64 的 Python 3.13 依赖按目标平台预演解析通过，另在 WSL Ubuntu 22.04 运行了独占发布测试。未验证 Linux 全套依赖安装、服务器驱动、GPU 吞吐量、模型效果及实机安全性。
- 独立审查后的回归覆盖 Python 调用方已导入 LeRobot 的情况。分别隐藏合成数据的 MP4、数据 Parquet、段元数据 Parquet，阻断并监测 Hub 查询和下载入口，三种情况均在本地报错。Windows 和 WSL 都拒绝替换已存在的空目录，并能发布到新路径。
