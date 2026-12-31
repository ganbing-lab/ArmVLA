# X-VLA 本地离线推理与性能测试

用项目导出的 LeRobot v3.0 数据，在本机测量 [lerobot/xvla-base](https://huggingface.co/lerobot/xvla-base/tree/cdb7964e4fe842935d671bfab5a5ebe00a96648c) 每次生成完整动作块的延迟与显存。程序只读本地数据和模型，不访问摄像头、串口或机械臂。

**仅用于算力验证。** 基础权重的动作头是 `ee6d`，每块 30 步，每步 20 维，包含两组位置、旋转和夹爪预测。程序保留 `predict_action_chunk` 的模型空间输出，未反归一化。当前七维关节输入与预训练本体的语义不同，不能把输出截成 7 或 14 维、与关节示教直接比较或发送给硬件。七维关节微调和评估请使用[独立训练入口](xvla-training.md)。实机验证仍需单独完成。

## 准备环境与权重（一次性联网）

在仓库根目录打开新的 PowerShell，使用独立虚拟环境。转换环境继续使用 LeRobot 0.7.1。推理环境固定 LeRobot 0.7.0，避开 0.7.1 导入其他策略时引用的 PyTorch 2.9.1 缺失编译选项。以下示例适用于 Windows x64、Python 3.13.9 和支持 CUDA 12.8 的 NVIDIA 驱动。

```powershell
New-Item -ItemType Directory -Force output/tmp | Out-Null
$env:TMP = $env:TEMP = $env:TMPDIR = "$PWD/output/tmp"
$env:UV_CACHE_DIR = "$PWD/output/uv"
$env:UV_PYTHON_INSTALL_DIR = "$PWD/output/python"
$env:HF_HOME = "$PWD/output/hf"
$env:TORCH_HOME = "$PWD/output/torch"
$env:CUDA_CACHE_PATH = "$PWD/output/cuda"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "2"
uv venv --python 3.13.9 train/xvla/.venv
$py = "train/xvla/.venv/Scripts/python.exe"
uv pip install --python $py torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $py -r train/xvla/requirements.txt
uv pip check --python $py
& $py -c "import torch; print(torch.__version__,torch.cuda.get_device_name())"
```

模型权重约 3.52 GB。仅下载下面指定的文件，分词器不需要 BART 模型权重。离线电脑可直接复制准备好的两个目录，通过 `--checkpoint` 和 `--tokenizer` 指定其他本地位置。

```powershell
$hf = "train/xvla/.venv/Scripts/hf.exe"
& $hf download lerobot/xvla-base config.json model.safetensors policy_preprocessor.json --revision cdb7964e4fe842935d671bfab5a5ebe00a96648c --local-dir output/xvla-base
& $hf download facebook/bart-large config.json tokenizer_config.json tokenizer.json vocab.json merges.txt --revision cb48c1365bd826bd521f650dc2e0940aee54720c --local-dir output/bart-large
Get-FileHash output/xvla-base/model.safetensors -Algorithm SHA256
```

权重 SHA256 应为 `f05bc0fab1c9523d7f5d6b41a651313641ca2227a88822249845da8e20e036c9`。模型和结果都不要提交。

## 测试本地数据

先按[转换与验证手册](training.md)准备完整的单臂导出目录，包括来源映射、元数据、表格和视频。下例将 `$data` 替换为实际路径。模型推理时强制 Hugging Face 离线，缺文件直接报错。

测速可用正式、虚拟或历史示教。当前导出的遥测单位、特征、统计项和 Parquet 列必须一致。所有选项都从 `observation.state` 读取七维位置，速度、电流和负载不拼入模型。旧版纯位置导出若同时缺少 `telemetry_units` 和 `test_only`，仅兼容基础模型测速。训练与留出评估需要新版来源映射。

```powershell
$data = "dataset/lerobot"
& $py -m train.xvla --dataset $data --output output/smoke --warmup 1 --iterations 3
& $py -m train.xvla --dataset $data --output output/single --iterations 1000
& $py -m train.xvla --dataset $data --output output/dual --iterations 1000 --profile dual-sim
```

| 模式 | 状态 | 模型收到的有效画面 |
|---|---|---|
| `single`（默认） | 单臂 7 维 | 全局、腕部，第三路由策略填充并屏蔽 |
| `dual-sim` | 复制同一帧单臂状态得到 14 维 | 全局、腕部、重复的腕部 |

两种模式都使用原始任务文本和官方预处理器，按模型相机顺序映射，按配置缩放并填充画面和状态。模拟模式只增加模型的有效视觉输入，不测第三路视频采集或解码，也不能验证真正的双臂协作。基础模型内部仍按自身的末端表示处理状态通道。

- `--cameras chest wrist` 按全局、腕部顺序指定数据集键名的后缀。
- `--start 0` 是全局帧索引。默认重复起始帧预热 5 次，再连续测 100 帧，可跨片段。范围不能超过数据集长度。每次调用都重新生成完整块，使用固定初始随机种子（`--seed 42`），不复用动作队列。
- 默认使用 CUDA BF16。可显式指定 `--dtype float32` 或 `--device cpu`（默认 FP32）。没有可用 CUDA 时不会自动改用 CPU。
- 默认使用基础权重的 10 个去噪步骤。可加 `--denoising-steps 3` 做延迟对照，比较时保持相同的帧范围。减少去噪步数可能影响动作质量，须在微调后另行评估。
- 每次使用新输出目录。只有运行完成才写入 `report.json`，异常中断时可能保留部分 `chunks.jsonl`。

## 解读结果

- `report.json` 记录设备、依赖版本、输入映射、动作形状和耗时（毫秒，均值、P50、P95、P99、最大值）。`peak_allocated_mib` 和 `peak_reserved_mib` 为本次进程 PyTorch CUDA 分配和预留峰值，包含加载和预热，不含其他程序或驱动开销。CPU 下为 null。
- `latency.svg` 蓝线为模型时间，橙线为整个离线流程，虚线标出 200 ms 参考目标。模型计时在 GPU 同步后开始，完成时再次同步。流程时间包含本地读帧、预处理、模型、回传和有限值检查。两项均不含预热、模型加载和写盘。
- `chunks.jsonl` 每个被测样本一行，包含全局索引、片段号、帧号、任务文本、两项延迟以及完整 `raw_chunk`。用相同起始索引、帧数和精度比较两种模式。模型延迟不能直接换算为机械臂控制频率。

## 2026-12-27 本机验证

在 RTX 4060 Laptop 8 GB 上按上述版本运行。数据集包含两条示教，共 1,581 帧，20 Hz，全局画面 1280×720，腕部画面 640×480。各组使用 BF16、批量 1、种子 42，从第 0 帧开始，预热 5 次后计时。

```powershell
foreach ($mode in "single", "dual-sim") {
    & $py -m train.xvla --dataset $data --profile $mode --iterations 1000 --output "output/$mode-1000"
}
foreach ($steps in 10, 3) {
    & $py -m train.xvla --dataset $data --profile single --iterations 100 --denoising-steps $steps --output "output/steps-$steps"
}
```

| 输入与去噪步数 | 次数 | 模型中位数 / P95（ms） | 全流程中位数 / P95（ms） | 峰值分配（MiB） |
|---|---:|---:|---:|---:|
| 单臂，10 步 | 1,000 | 364.9 / 851.3 | 515.6 / 1126.1 | 1773.8 |
| 模拟双臂，10 步 | 1,000 | 297.4 / 563.7 | 420.8 / 752.1 | 1807.0 |
| 单臂，10 步对照 | 100 | 303.2 / 396.2 | 436.7 / 563.7 | 1773.8 |
| 单臂，3 步对照 | 100 | 124.5 / 186.3 | 255.2 / 339.9 | 1773.8 |

两组长测都连续完成 1,000 次，跨越第 860 帧的片段边界。逐行核对了任务、索引、30×20 输出形状和有限值，并复算延迟。各组分时运行，系统负载未隔离，不能据此推断三路输入比两路更快。单臂长测中最慢的模型调用耗时 5,210 ms。两组长测的模型中位数均超过 200 ms 参考值。短测中 3 步的模型 P95 低于 200 ms，但全流程中位数仍高于该值，且尚未评估减少去噪步数的动作质量影响。
