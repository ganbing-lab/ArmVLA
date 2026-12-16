# Linux 训练流程

> 从仓库根目录运行 python -m unittest discover -s train/tests -t train/tests，使 Linux 端能导入同仓库的 collect.timestamps。双路对齐与未来指令预处理见 [数据格式](data_format.md)。下文的 LeRobot 转换、训练启动及部署脚本为计划接口。训练前需替换配置占位路径，验证模型加载器动作索引、增量处理和小样本训练。

## 环境准备

参考 Lingbot VLA 官方安装文档：

```bash
conda create -n lingbotvla python=3.12 -y
conda activate lingbotvla
git clone https://github.com/Robbyant/lingbot-vla.git
cd lingbot-vla
bash install.sh
```

要求：Python 3.12、PyTorch 2.8、CUDA 12.8。

下载预训练权重：

```bash
python3 scripts/download_hf_model.py \
  --repo_id robbyant/lingbot-vla-4b \
  --local_dir lingbot-vla-4b
```

同时需要下载：
- `Qwen/Qwen2.5-VL-3B-Instruct`
- `robbyant/lingbot-depth-pretrain-vitl-14`（使用depth版本时需要）

---

## 完整流程

### Step 1：传输数据

从 Windows 把 `dataset/raw/` 目录传到 Linux 服务器（rsync 或 scp）：

```bash
rsync -avz dataset/raw/ user@server:/path/to/project/dataset/raw/
```

### Step 2：转换为 LeRobot v3.0

```bash
cd train
python convert/to_lerobot.py \
  --input ../dataset/raw \
  --output ../dataset/lerobot \
  --fps 30
```

转换脚本按每个 episode 的 `chest_frames.csv` / `wrist_frames.csv` 时间戳做最近邻匹配（`train/convert/align.py`），并对每个 episode 打印匹配率；不要按帧号硬对齐。

转换完成后验证格式：

```bash
python -c "
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('../dataset/lerobot')
print(ds)
print(ds[0])
"
```

### Step 3：计算归一化统计量

```bash
cd lingbot-vla
bash ../train/scripts/compute_norm.sh
```

会在 `assets/norm_stats/my_arm.json` 生成归一化参数。

### Step 4：启动训练

```bash
bash ../train/scripts/train.sh
```

训练配置文件为 `train/configs/train_config.yaml`，关键参数：

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| micro_batch_size | 32 | 每GPU批大小 |
| gradient_accumulation_steps | 1 | 梯度累积 |
| max_steps | 20000 | 单任务约需20k步 |
| lr | 5e-5 | 学习率 |
| save_steps | 5000 | checkpoint保存间隔 |

GPU显存估算：Lingbot VLA-4B 在 bfloat16 + FSDP2 下，单卡 A100 80G 可跑 batch_size=32。

### Step 5：评估

开环评估（不需要实体机器）：

```bash
cd lingbot-vla
export QWEN25_PATH=Qwen/Qwen2.5-VL-3B-Instruct
python scripts/open_loop_eval.py \
  --model_path output/checkpoints/*/hf_ckpt \
  --data_path ../dataset/lerobot \
  --use_length 50
```

---

## 部署（推理→控制）

在 Linux 上启动推理服务，Windows 通过网络接收关节角度：

```bash
cd lingbot-vla
export QWEN25_PATH=path/to/Qwen2.5-VL-3B-Instruct
python -m deploy.lingbot_vla_policy \
  --model_path output/checkpoints/*/hf_ckpt \
  --use_compile \
  --use_length 25 \
  --port 8888
```

Windows 端 `deploy/run_policy.py` 连接到该服务，发送图像+语言指令，接收动作序列并发给执行臂。

---

## 常见问题

**Q: 训练数据不足（<80条）时效果差？**
可先在少量数据（10-20条）上验证流程打通，然后扩充数据量。

**Q: 视频和关节角度时间戳不对齐？**
先看 `meta.json` 的 `num_frames` 与 `frame_counts` 是否差很多，再看转换时打印的匹配率（`align.coverage`，正常应 >95%）。匹配率低说明采集中相机掉帧或串口读取卡顿，应重新采集；不要用插值或按帧号对齐掩盖问题。

**Q: 推理速度不够（>100ms/step）？**
使用 `--use_compile` 开启 torch.compile，或将 `--num_denoising_step` 从默认值改为 5。
