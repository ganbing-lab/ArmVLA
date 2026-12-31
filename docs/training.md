# 机器人学习框架 · 架构与操作手册

## 分层和交付状态

| 层 | 职责与产物 | 当前状态 |
|---|---|---|
| 自研硬件控制 | 串口、舵机标定、主从映射、限位、回读，见[硬件说明](hardware.md) | 已有，采集闭环保持独立 |
| 自研采集 | 约 50 Hz 周期、可配置多路视频（默认每路 30 FPS）、逐帧时间戳、快照、质检与语言 | 已有，RAW v2 为长期保留的原件 |
| 标准转换 | 预检、时间对齐、分段、LeRobotDataset v3.0、源映射、官方回读 | 已实现，单执行臂 7 至 28 维观测、7 维动作、可配置多相机 |
| 策略训练 | 按模型绑定特征、处理器、动作窗口、归一化、训练配置和检查点 | 已支持 [X-VLA 单臂微调和续训](xvla-training.md)，ACT 等策略待接入 |
| 离线推理基准 | [X-VLA 单臂与模拟双臂](xvla.md)，测动作块延迟和显存 | 已实现，不控制机械臂 |
| 评估 | 按源轨迹拆分训练和留出集，离线回放、动作误差和延迟 | [统一离线评估框架](policy_evaluation.md)及 X-VLA 留出集评估已实现，实机闭环待验证 |
| 实机推理 | 同一输入输出约定下的本地进程或 Linux GPU 服务，返回带时间、有效期和本体 ID 的目标序列 | 计划 |
| 实机部署与安全控制 | 本地独立校验标定、限位、速度、反馈时效及急停，拒绝超时或不匹配的动作块 | 计划，当前工具没有机械臂控制入口 |

同一源轨迹拆出的所有片段必须分到同一集合。训练时在训练集上拟合模型统计量，评估时固定它们并记录数据版本、源 ID、任务筛选、处理器和检查点。未标注结果的示教单列，不能计入成功率分子或已知结果的分母。

当前一个数据集使用一个 `robot_type`，七个关节名取自录制快照。未来将本体 ID、标定、相机安装版本和 URDF 版本关联起来。双执行臂需要扩展采集与校验的维度约束和左右关节前缀，再建立独立的 14 维数据集。正向运动学与末端位姿应记录坐标系、姿态表示和变换版本，派生视图保留原绝对关节目标。

## 安装独立环境

从仓库根目录执行。根 `pyproject.toml` 和采集虚拟环境保持原样。训练目录下的 `.venv` 单独管理，避免用根项目的 `uv run` 启动转换。建议 uv 0.12.0、CPython 3.13.9 x64。Windows 测试用 PyTorch 2.9.1 CPU、torchvision 0.24.1、PyAV 15.1.0。读写显式选择 PyAV，避免依赖本机 TorchCodec 的动态库发现。

选择 [LeRobot v0.7.1 正式发布](https://github.com/huggingface/lerobot/releases/tag/v0.7.1)，确认[依赖声明](https://github.com/huggingface/lerobot/blob/v0.7.1/pyproject.toml)要求 Python ≥3.12，使用 dataset extra。[数据格式版本常量](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/dataset_metadata.py)为 v3.0。[官方 Dataset API](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/datasets/lerobot_dataset.py)负责完整回读。导出使用同版本 LeRobotDatasetMetadata、特征表和统计接口，按源轨迹直接写 PyArrow 和 PyAV 分片。TorchCodec 0.9.1 与 PyTorch 2.9 的配对见[兼容表](https://github.com/meta-pytorch/torchcodec#installing-torchcodec)。升级须重跑真实往返测试。

Windows PowerShell，使用新的终端。以下变量也让临时文件和缓存留在当前工作树内。

```powershell
New-Item -ItemType Directory -Force output/tmp | Out-Null
$env:TMP = $env:TEMP = $env:TMPDIR = "$PWD/output/tmp"
$env:UV_CACHE_DIR = "$PWD/output/uv"
$env:UV_PYTHON_INSTALL_DIR = "$PWD/output/python"
$env:HF_HOME = "$PWD/output/hf"
$env:TORCH_HOME = "$PWD/output/torch"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
uv venv --python 3.13.9 train/.venv
uv pip install --python train/.venv/Scripts/python.exe -r train/requirements-windows.txt
uv pip check --python train/.venv/Scripts/python.exe
. ./train/.venv/Scripts/Activate.ps1
```

Linux x86_64，以下版本在 Windows 上做了目标平台依赖解析，尚未在服务器安装运行。GPU 环境需匹配锁定的 CUDA 12.8 运行库及服务器驱动。具体模型的 training extra 和权重后续在单独环境验证。

```bash
mkdir -p output/tmp
export TMPDIR="$PWD/output/tmp" UV_CACHE_DIR="$PWD/output/uv" UV_PYTHON_INSTALL_DIR="$PWD/output/python"
export HF_HOME="$PWD/output/hf" TORCH_HOME="$PWD/output/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
uv venv --python 3.13.9 train/.venv
source train/.venv/bin/activate
uv pip install -r train/requirements-linux.txt
uv pip check
```

## 离线转换与验证

安装依赖后无需 Hub 账号或模型。以下命令假设 RAW 位于当前项目的数据目录。独立 worktree 应把输入替换成原目录绝对路径。输出必须在任务工作树内，并且位于 RAW 目录外。

```bash
python -m train.convert.to_lerobot --input dataset/raw --dry-run
python -m train.convert.to_lerobot --input dataset/raw --output dataset/lerobot --fps 20
python -m train.convert.validate --input dataset/raw --dataset dataset/lerobot
python -m unittest discover -s train/tests -t train/tests -v
```

- 默认枚举输入目录下所有 `episode_*` 子目录，按名称排序。可重复指定 `--episode episode_20261220_001 --episode episode_20261220_003`，按给定顺序导出。帧率为正整数，默认 20。用 `--robot-type single_arm_7d` 指定整批本体标识。
- 单独运行 `--dry-run` 会完整解码视频，返回 JSON 摘要，不创建数据集。正常导出先检查表格、对齐和视频容器，在编码过程中顺序解码至末尾，核对实际帧数、损坏标志和尺寸，包括未选中的尾帧。转换使用相邻临时目录，失败不发布，拒绝覆盖已有目录。保持输入和待验证目录静止。
- 每条 RAW 每路相机连续编码一个 H.264 MP4，保留原分辨率，关闭 B 帧，最多四路并行。一个源轨迹写一个 Parquet，片段各占一组行，在元数据中分别记录起止偏移。物理文件共享不影响训练片段边界，单帧片段也保留。各段图像统计沿用官方空间抽样网格，以 256 档直方图计算 RGB 均值、标准差和经验分位数，分位数与原近似算法可能略有差异。视频有损，应保留 RAW。
- 导出按行组回读 Parquet，核对视频包数与全部时间戳，并比较每条源轨迹每路首、中、尾样本的 RGB。网页在发布前还会用 RAW 核对全部关节、动作和片段映射。抽检不能保证未抽中画面正确，训练前建议运行完整验证。
- 导出时分别实测首条源轨迹各相机的硬件解码和所有相机分辨率的并发编码。优先尝试 NVIDIA NVDEC 和 NVENC，其他平台按本机 PyAV 和驱动可用性选择。任一方向不支持时，该方向使用 CPU。硬件处理出错时丢弃临时结果，用 CPU 从头重试一次，仍失败则报告错误。命令行可加 `--cpu` 强制软件编解码。单独预检和完整验证保留独立的 CPU 解码。
- 回读命令需要对应 RAW。它会复核表格和映射、逐段确认本地 Parquet 和 MP4 分片齐备，缺片直接报错。RAW 顺序解码时同时核对帧数和画面，检查未入选的尾帧。PyTorch DataLoader 遍历所有行，片段内相邻帧合并为一次 LeRobot 多时间戳请求，各片段分别读取，逐帧校验原始匹配、各路 RGB、指令窗口和统计量。升级 LeRobot 时需复测流式接口和批量读取与逐条读取的一致性。CPU 解码可能需要数分钟。验收以验证命令成功为准。详细字段见[数据规范](data_format.md)，实测数据见[验证报告](lerobot_validation.md)。

网页转换默认导出三组遥测，可独立取消。命令行省略 `--telemetry` 时全部导出，加 `--telemetry current load` 只加电流和负载，单独加 `--telemetry` 则只导出位置观测。所有组合均保留七维位置目标和各路相机，并对完整 RAW 做预检。

### 训练输入

准备比较模型时，请先按[统一离线策略评估](policy_evaluation.md)固定来源划分。用 `train.evaluation.training.open_training_split` 读取指定的训练片段和对应向量统计。下面的通用加载示例会包含所有非测试来源。

转换要求每条示教都有完整的 `telemetry.csv`。实际选中的特征决定观测维度（7、14、21 或 28）。全选时，导出及验证分别处理 `observation.state`、`observation.velocity`、`observation.current`、`observation.load` 的七维 float32 值及统计量。四项都来自网格时刻附近的同一条实测反馈。电流和负载保留舵机方向。用下列方式处理 LeRobotDataset 的单个样本或 PyTorch DataLoader 的批次。

```python
from torch.utils.data import DataLoader
from train.observations import load_training_dataset, observation_keys, pack_observation

ds = load_training_dataset("dataset/lerobot/pick/demo20")
keys = observation_keys(ds.features)
batch = next(iter(DataLoader(ds, batch_size=4)))
observations = pack_observation(batch, keys=keys)  # 全选时 [B, 28]
positions = pack_observation(batch, keys=("observation.state",))  # [B, 7]，原始 rad
actions = batch["action"]  # [B, 7] 或带时间窗口的 [B, T, 7]
```

项目入口 `load_training_dataset` 按来源清单排除 `test_only=true` 的片段，若全为测试数据则拒绝训练。直接使用官方加载器复核流程会读到所有片段。混合导出的统计量也包含测试片段，训练时需在排除测试和留出片段后重新拟合统计量。校验和试跑不能代替正式训练。

拼接顺序为位置、角速度、电流、负载，跳过未导出的组，每组从 j1 到夹爪。传入 `stats` 时按每项、每个关节独立减均值并除以标准差（下限 1e-6）。省略时保留原单位。若导出集仅含训练样本，可直接传 `ds.meta.stats`。按需用 `keys` 指定子集和顺序，训练与推理应保存并复用相同的顺序及统计量。图像和七维动作单独传给模型。动作窗口仍使用 `action_is_pad` 屏蔽填充。

### 不同相机配置的轨迹

转换器从每条 RAW 的 `meta.json` 和 `config.json` 读取相机，使用每路独立的逐帧表选择图像。无需重复传入相机列表，也不读取现在的采集配置。相机名称和分辨率相同、顺序不同的轨迹可以一起导出。不同视角集合或分辨率无法放入同一个固定特征表，预检会列出不兼容的轨迹。请分组选择，例如前两条为双摄、第三条为三摄时可执行以下命令。

```bash
python -m train.convert.to_lerobot --input dataset/raw --episode episode_A --episode episode_B --output dataset/pair
python -m train.convert.to_lerobot --input dataset/raw --episode episode_C --output dataset/triple
```

请将示例 ID 替换为实际目录名。批次之间不会自动删去额外视角或补黑帧。`recording.fps` 控制录制质检网格，`cameras.<name>.fps` 是该设备标称频率，转换命令的 `--fps` 控制训练网格。若某路帧率过低，半步容差内可能无匹配，导致可用样本减少或分段。模型所需视角和顺序仍由模型适配决定。

## 模型接入进度

1. **X-VLA** 已支持[本地离线基准](xvla.md)和[单臂微调](xvla-training.md)。所有遥测导出组合都保留七维位置。当前适配器只将位置、两路 RGB 和指令送入模型。使用 `--plan` 复用正式留出计划，评估时可导出七维绝对关节预测供统一评分。
2. **ACT** 计划先在本地 8 GB 显存预算下验证小批量前向、反向及短序列过拟合。将两种原始尺寸适配为模型需要的输入，检查七维绝对动作块、段尾掩码和反归一化。按关节报告弧度误差，单列夹爪。
3. **SmolVLA** 复用同一留出集。验证中英文指令的分词与截断、视角顺序、状态和动作补齐及掩码，比较语言切换和单摄遮挡的影响。实测显存后选择冻结范围和批量。
4. **后续候选** 包括 MolmoAct2、π0.5、EVO-1、GR00T 和 LingBot-VLA 2.0。分别核实模型版本、许可、处理器和算力条件。尚未验证这些模型在本项目上的训练或部署。

### 原有 LingBot 资料

保留 [robot_config.yaml](../train/configs/robot_config.yaml) 与 [train_config.yaml](../train/configs/train_config.yaml) 作为[早期 LingBot VLA](https://github.com/Robbyant/lingbot-vla)的适配草案。草案按四组观测分别映射六个臂关节和一个夹爪，动作只映射位置。选择性导出后可用 `train.observations.lingbot_configs(ds.features)` 获取匹配的训练和机器人配置字典。模型内部仍用 camera_chest 和 camera_wrist，来源改为标准 chest 和 wrist 键。旧配置的 Qwen2.5-VL、可选深度权重、FSDP、归一化路径和超参数只用于后续核对，不代表 LingBot-VLA 2.0 已适配。

复查旧加载器的[动作块索引](https://github.com/Robbyant/lingbot-vla/blob/main/lingbotvla/data/vla_data/base_dataset.py)和[特征变换](https://github.com/Robbyant/lingbot-vla/blob/main/lingbotvla/data/vla_data/utils.py)时，应以当前行作为第一个未来目标，仅在适配器中对前六维减一次当前状态，夹爪保持绝对值。固定上游提交后用非静止序列检查逆变换，再考虑训练与远程推理。
