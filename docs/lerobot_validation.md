# RAW v2 → LeRobotDataset v3.0 实测报告

## 2026-12-28 遥测复验

下表中的三条历史示教已标记为「过时的，仅用于测试流程」。原始文件补齐 5,809 行零值遥测，保留原有编码器角度、指令、视频和时间戳。20 Hz 全选导出得到 2,357 行，官方加载器逐帧核验四组观测、指令窗口、图像和统计量通过。项目训练加载器排除全部三条。非零遥测和八种勾选组合另用模拟数据测试，实机读数精度尚未验证。

## 初次验证环境

2026-12-26 在 Windows x64 的独立任务工作树执行，基线 `3ef75dd`。原件只读，输出留在任务工作树，不纳入 Git。未上传数据、连接机械臂、加载模型或训练。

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
$raw = "dataset/raw"  # 在独立工作树中请换成原始数据的绝对路径
python -m train.convert.to_lerobot --input $raw --dry-run
python -m train.convert.to_lerobot --input $raw --output dataset/armvla20 --fps 20
python -m train.convert.validate --input $raw --dataset dataset/armvla20
python -m unittest discover -s train/tests -t train/tests -v
```

- 转换环境中 26 项测试全部通过。合成数据覆盖中英文、不同频率、缺行分段、单帧片段、视频损坏、文件缺失、非有限值、错位、来源、门槛、快照和输出保护。额外的 30 Hz 短段测试曾发现 H.264 重排引发解码时间戳冲突，含单帧段的批次关闭 B 帧后通过。
- 在原采集解释器中执行 `python -B -m unittest discover -s collect/tests -t collect/tests`，105 项通过。采集解释器运行训练侧测试时 15 项通过，跳过的 11 项依赖 LeRobot，均在隔离转换环境运行通过。
- `uv pip check` 和 Windows 锁定版本安装预演通过。Linux x86_64 的 Python 3.13 依赖按目标平台预演解析通过，另在 WSL Ubuntu 22.04 运行了独占发布测试。未验证 Linux 全套依赖安装、服务器驱动、GPU 吞吐量、模型效果及实机安全性。
- 独立审查后的回归覆盖 Python 调用方已导入 LeRobot 的情况。分别隐藏合成数据的 MP4、数据 Parquet、段元数据 Parquet，阻断并监测 Hub 查询和下载入口，三种情况均在本地报错。Windows 和 WSL 都拒绝替换已存在的空目录，并能发布到新路径。

## 2026-12-27 按源轨迹流式写入回归

Windows，基线 `d38cfe9`，LeRobot 0.7.1。只读使用上表的 3 条双摄 RAW，合计约 118 秒。输出在任务工作树的 `output/` 中。未连接机械臂。使用 NVDEC 与 NVENC。以下为单次测量，电脑负载、缓存和驱动会影响时间。

| 训练频率 | 训练帧数 | 逻辑片段 | 视频文件 | 网页点击转换至快检完成并载入 | 另行完整回读 |
|---|---:|---:|---:|---:|---:|
| 20 Hz | 2357 | 3 | 6 | 54.0 秒 | 155 秒 |
| 30 Hz | 3442 | 98 | 6 | 61.5 秒 | 197 秒 |

- 使用无头 Edge 操作本地查看器，检查两档分段预估、移动端面板宽度、任务期间展开数据集列表、结束后切回 RAW。按每段每路读取首帧 JPEG。30 Hz 的 98 段中有 70 段不足一秒。保持半步对齐容差，未跨缺口合并。
- 单独调用 `convert(raw, dest, fps=20)` 再调用 `validate(raw, dest)`，旧版用时 55 和 89 秒，新版用时 36 和 155 秒。20 Hz 的网页导出和新旧命令行导出来源映射逐字节相同。20 Hz 完整回读针对新版命令行输出，30 Hz 针对网页输出。回读期间另有任务运行，未证明完整回读提速。两档的状态、动作窗口和统计量核验通过，各相机最大单帧 RGB 平均绝对误差均小于 1.4。
- 在转换环境运行 `python -B -m unittest discover -s train/tests -t train/tests -v`，56 项通过。在独立查看器环境运行 `python -B -m unittest discover -s train/tests -t train/tests -p "test_viewer*.py" -v`，17 项通过。`node --check train/viewer/app.js` 和 `git diff --check` 通过。未在 Linux 或其他显卡实测。

## 2026-12-27 数据集命名与兼容回归

在 Windows 上通过无头 Edge 新建合成数据集，默认名符合 `armvla_YYYYMMDD_HHMMSS`，23 帧导出后自动打开，`source_map.json` 记录的本体类型为 `single_arm_7d`。查看器自动发现旧版双摄导出，调用 `validate(raw, dataset)` 完整回读 2 个片段共 1,581 帧，状态、动作窗口和统计量通过。未重命名原有数据集。

| 环境 | 验证命令 | 结果 |
|---|---|---|
| 采集 | `python -B -m unittest discover -s collect/tests -t collect/tests` | 128 项通过 |
| 查看器 | `python -B -m unittest discover -s train/tests -t train/tests -p "test_viewer*.py" -v` | 20 项通过 |
| 转换 | `python -B -m unittest discover -s train/tests -t train/tests -v` | 60 项通过 |
| 静态检查 | `node --check train/viewer/app.js`、`git diff --cached --check` | 通过 |
