"""Run with python -m train.xvla from the project root."""
import argparse
import os
from pathlib import Path


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="X-VLA 离线动作块基准（仅模型空间，不控制硬件）")
    parser.add_argument("--dataset", required=True, type=Path, help="本项目导出的单臂 v3.0 根目录")
    parser.add_argument("--checkpoint", type=Path, default=Path("output/xvla-base"))
    parser.add_argument("--tokenizer", type=Path, default=Path("output/bart-large"))
    parser.add_argument("--output", required=True, type=Path, help="新的结果目录，不覆盖已有文件")
    parser.add_argument("--profile", choices=("single", "dual-sim"), default="single",
                        help="dual-sim 复制单臂状态和腕部画面，仅模拟算力负载")
    parser.add_argument("--cameras", nargs=2, metavar=("GLOBAL", "WRIST"), default=["chest", "wrist"])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"))
    parser.add_argument("--start", type=int, default=0, help="数据集全局帧索引")
    parser.add_argument("--warmup", type=int, default=5, help="重复起始帧预热次数")
    parser.add_argument("--iterations", type=int, default=100, help="按顺序测试的帧数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--denoising-steps", type=int, help="可选的去噪步数对照实验，默认沿用权重配置")
    args = parser.parse_args(argv)
    if args.start < 0 or args.warmup < 0 or args.iterations <= 0:
        parser.error("start 和 warmup 必须非负，iterations 必须为正")
    if args.denoising_steps is not None and args.denoising_steps < 1:
        parser.error("denoising-steps 必须为正")
    if args.output.exists():
        parser.error(f"输出目录已存在，请更换 --output: {args.output}")
    for path in (args.dataset, args.checkpoint, args.tokenizer):
        if args.output.resolve().is_relative_to(path.resolve()):
            parser.error("输出目录不能位于输入目录内")
    args.dtype = args.dtype or ("bfloat16" if args.device == "cuda" else "float32")
    return args


def run(args):
    from importlib.metadata import version

    # Set these before importing LeRobot, datasets, transformers or huggingface_hub.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.xvla import XVLAConfig, XVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    from .benchmark import measure, save_report
    from .inputs import input_layout, open_export

    cuda = args.device == "cuda"
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请安装 CUDA 版 PyTorch 或显式选择 --device cpu")
        if args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("当前显卡不支持 BF16，请尝试 --dtype float32")
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    root = args.dataset.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    tokenizer = args.tokenizer.resolve(strict=True)
    for path in (checkpoint / "config.json", checkpoint / "model.safetensors",
                 checkpoint / "policy_preprocessor.json", tokenizer / "tokenizer.json"):
        if not path.is_file():
            raise FileNotFoundError(path)

    reader, info = open_export(root, args.cameras)
    if args.start + args.iterations > len(reader):
        raise ValueError(f"测试区间超出数据集 {len(reader)} 帧，请调整 --start 或 --iterations")
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True, token=False,
                                             cli_overrides=[f"--device={args.device}"])
    if not isinstance(config, XVLAConfig) or config.action_mode != "ee6d":
        raise ValueError("当前基准仅支持 lerobot/xvla-base 的 ee6d 动作空间")
    config.dtype = getattr(torch, args.dtype)
    if args.denoising_steps is not None:
        config.num_denoising_steps = args.denoising_steps
    dual = args.profile == "dual-sim"
    camera_map = input_layout(config, args.cameras, dual)
    preprocess = PolicyProcessorPipeline.from_pretrained(
        checkpoint, config_filename="policy_preprocessor.json", local_files_only=True, token=False,
        overrides={"device_processor": {"device": args.device},
                   "tokenizer_processor": {"tokenizer_name": str(tokenizer)}})
    policy = XVLAPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, token=False)
    print(f"{args.profile} {args.device} {args.dtype} → {args.output}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "chunks.jsonl").open("x", encoding="utf-8") as stream:
        times = measure(reader, preprocess, policy, camera_map, dual, start=args.start,
                        warmup=args.warmup, iterations=args.iterations, stream=stream,
                        synchronize=torch.cuda.synchronize if cuda else lambda: None)

    report = dict(profile=args.profile, simulated_dual=dual, dataset=str(root), fps=info["fps"],
                  state_dim=14 if dual else 7, camera_map=camera_map,
                  checkpoint=str(checkpoint), tokenizer=str(tokenizer), seed=args.seed,
                  start=args.start, warmup=args.warmup, iterations=args.iterations,
                  action_mode=config.action_mode, chunk_size=config.chunk_size,
                  action_dim=config.action_feature.shape[0], denoising_steps=config.num_denoising_steps,
                  output_space="raw model output only; not ORCA joint commands",
                  torch=torch.__version__, lerobot=version("lerobot"), transformers=version("transformers"),
                  device=args.device, dtype=args.dtype,
                  gpu=torch.cuda.get_device_name() if cuda else None,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if cuda else None)
    save_report(args.output, report, *times)


if __name__ == "__main__":
    run(arguments())
