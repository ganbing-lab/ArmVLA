# 在 Linux GPU 上微调单臂 X-VLA

从 Windows 准备一个可解压的 Arm-XVLA 目录。训练使用本地 LeRobot v3.0 导出、官方 X-VLA Base、BART 分词器及 PyTorch。无需把数据公开到 Hugging Face，也无需把 Windows 环境复制到 Linux。服务器须能访问 PyTorch、PyPI 等安装源，已打包权重时不再访问模型仓库。

## 1. 在 Windows 打包

在包含本脚本的项目根目录打开 PowerShell，用 Python 3.12 或更高版本执行。把路径换成要上传的那一个**完整导出目录**。下例使用本机现有数据和已下载权重。

```powershell
$py = 'E:/ORCA/Arm-XVLA/train/xvla/.venv/Scripts/python.exe'
$data = 'E:/ORCA/Arm/dataset/lerobot/test/orca_20261227_151826'
& $py -m train.xvla.pack --dataset $data --assets E:/ORCA/Arm-XVLA/output
scp -P 22 output/Arm-XVLA.tar user@host:/workspace/
```

用服务器实际 SSH 端口、用户名、地址和持久化磁盘替换示例值。只传给你授权存放示教视频和指令的服务器。脚本通过白名单打包训练代码、选定导出的元数据、源映射、Parquet、视频和指定模型文件。原始 RAW、.git、虚拟环境、缓存及已有训练结果不在包内。旧版映射统一存为 source_map.json。指定 `--output output/next.tar` 生成其他文件，已有包不覆盖。

- 省略 `--assets` 时，服务器安装脚本会从 Hugging Face 下载固定版本的基础模型和分词器。基础模型权重约 3.52 GB。
- 省略 `--dataset` 时，只打包代码和可选模型。单独把完整导出上传到服务器的 `Arm-XVLA/dataset/lerobot` 或给各条命令加 `--dataset /实际路径`。
- 也可以用 `scp -r` 上传解包后的 Arm-XVLA 目录。直接递归上传 Windows worktree 会附带不适用的 .git 指针、环境和大量缓存，且原始导出可能在另一个目录。

## 2. 在服务器安装并预检

使用新的工作目录解压，以免与旧模型或数据混合。目标环境为 Linux x86-64、支持 CUDA 12.8 与 BF16 的 NVIDIA 显卡和 uv。建议使用单张 40 GB 以上 GPU 验证正式配置，先检查 `nvidia-smi`。若未安装 uv，请先按 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/) 配置。

```bash
cd /workspace
mkdir -p run-01 && cd run-01
tar -xf ../Arm-XVLA.tar
cd Arm-XVLA
bash train/xvla/setup.sh
```

setup.sh 建立独立的 `output/linux-venv`，校验 CUDA 和权重 SHA256，检查两路 RGB、七维关节表、源轨迹映射、视频读取和样本窗口。已有模型目录必须完整。训练和评估强制离线。安装后可重复 `bash train/xvla/run.sh check`。相机默认 chest 和 wrist，自定义用 `--cameras 全局名 腕部名` 指定，在预检及首次训练时保持一致。大数据集校验哈希需要顺序读取全部文件。

## 3. 先短训，再正式训练

```bash
bash train/xvla/train.sh --config single_arm --steps 100 --save-every 50 --output output/trial
bash train/xvla/evaluate.sh --checkpoint output/trial/checkpoints/last --eval-samples 16
```

默认批量 1，每步随机抽取完整的 30 帧窗口。检查 loss、梯度和峰值显存是否有限。两条轨迹只能验证流程。正式训练前应补充高质量示教，按源轨迹留出独立样本。以下为实验起点，步数按留出误差和可用资源调整。在 tmux 等持久终端内运行长任务。

```bash
bash train/xvla/train.sh --dataset /workspace/formal --output output/formal \
  --tune action --batch-size 4 --steps 5000 --save-every 1000 --holdout 5
bash train/xvla/resume.sh --dataset /workspace/formal --checkpoint output/formal/checkpoints/last --steps 6000
```

- `--tune action` 为默认，冻结视觉语言模型，训练动作 Transformer 和软提示。`prompts` 仅训练软提示，适合低成本测试。`full` 更新全部参数，视觉语言模块使用 0.1 倍学习率。采用 FP32 参数、BF16 自动混合精度、AdamW、固定学习率（默认 1e-4）和梯度裁剪。先小批量测实际显存。
- 训练目标是从当前行开始的七维绝对关节目标序列，包括夹爪。沿用预训练头内部 20 维，采用 LeRobot X-VLA 的 auto 模式，仅前 7 维计入损失。状态和动作各自在训练帧上计算均值、标准差，评估时反归一化。不会用下一片段补齐尾部。任何不足 30 帧的片段均需先筛选。
- 按来源映射中第一次出现的顺序，留出最后 N 条源示教及其所有片段。默认至少两条源轨迹时留一条，单条或 `--holdout 0` 时仅训练。未标注成功的轨迹也会被使用，开训前自行选好训练数据。离线 MAE 为均匀抽样窗口的逐关节平均绝对误差，单位沿用数据集，不能推导实机成功率。
- 检查点按步数写入 `checkpoints/step-XXXXXXXX`。命令中的 `last` 自动查找最高的完整步号。续训使用原训练参数，`--steps` 是目标总步数，须大于当前步号。数据、分词器和基础权重必须一致。可修改保存间隔和评估样本数。每次保留所有检查点，默认 action 模式每份约 3.7 GB，提前预留磁盘空间。
- 每次运行输出 loss CSV，保存时刷新 loss.svg。存在留出集时训练结束自动评估并保存 mae-步数.json。独立评估命令只读，结果打印到终端。

## 4. 下载与本地验证

每个检查点内的 `adapter.safetensors` 保存所有参与更新的参数，`recipe.json` 保存归一化统计、模式和来源校验信息。两者配合相同基础权重、分词器和训练代码可离线评估。续训另需 `trainer.pt`（AdamW 和随机状态），只加载自己信任的检查点。以刚才的 100 步试训为例，在 Windows 项目根目录执行。

```powershell
New-Item -ItemType Directory -Force output/trial-100 | Out-Null
$remote = 'user@host:/workspace/run-01/Arm-XVLA/output/trial/checkpoints/step-00000100'
scp -P 22 "$remote/recipe.json" "$remote/adapter.safetensors" output/trial-100/
& $py -m train.xvla.fit evaluate --checkpoint output/trial-100 --dataset $data --assets E:/ORCA/Arm-XVLA/output
```

本地评估也需要支持 CUDA BF16 的显卡；默认训练模式的评估比基础模型 BF16 推理占用更多显存。原有 `python -m train.xvla` 仅测基础模型的 ee6d 输出。训练脚本不连接机械臂，当前版本只支持单执行臂。
