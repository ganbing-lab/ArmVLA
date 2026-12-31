"""Single-GPU joint-space fine-tuning, resume and offline evaluation."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from safetensors.torch import load_file, save_file

from train.convert.validate import require
from train.evaluation import policies
from train.evaluation.data import destination
from train.observations import STATE

from .inputs import input_layout
from .windows import Windows, fingerprint, normalize

BASE_FILES = ("config.json", "model.safetensors", "policy_preprocessor.json")
TOKEN_FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "train", "resume", "evaluate"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset/lerobot"))
    parser.add_argument("--assets", type=Path, default=Path("output"))
    parser.add_argument("--output", type=Path, default=Path("output/screwdriver"))
    parser.add_argument("--checkpoint", type=Path, help="step-N 目录或 checkpoints/last")
    parser.add_argument("--config", choices=["single_arm"], default="single_arm",
                        help="单臂七维绝对关节训练，目前仅支持 single_arm")
    parser.add_argument("--cameras", nargs=2, default=["chest", "wrist"])
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--holdout", type=int, help="按正式源轨迹留出末尾 N 条，默认有两条及以上时留一条")
    split.add_argument("--plan", type=Path, help="复用 train.evaluation 的正式划分计划，最长 30 步")
    parser.add_argument("--tune", choices=("prompts", "action", "full"), default="action")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=100, help="含已完成步数的目标总步数")
    parser.add_argument("--save-every", type=int, default=1000)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--eval-samples", type=int, default=8)
    evaluation.add_argument("--predictions", type=Path, help="evaluate 时逐帧导出预测及计划至新目录，供统一评分")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.steps, args.batch_size, args.save_every, args.eval_samples) < 1 or not 0 < args.lr < 1:
        parser.error("步数、批量、间隔和评估样本数必须为正，学习率应在 (0,1) 内")
    if args.mode in ("resume", "evaluate") and not args.checkpoint:
        args.checkpoint = args.output / "checkpoints/last"
    if args.mode in ("train", "check") and args.checkpoint:
        parser.error("使用 resume 或 evaluate 加载训练结果")
    if args.mode in ("resume", "evaluate") and (args.plan or args.holdout is not None):
        parser.error("续训和评估沿用检查点中的划分，不能重新指定 --plan 或 --holdout")
    if args.predictions and args.mode != "evaluate":
        parser.error("--predictions 仅用于 evaluate")
    return args


def checkpoint_dir(path):
    if path.name == "last":
        # The newest completely published directory wins even after an interruption.
        choices = [d for d in path.parent.glob("step-*") if d.name[5:].isdigit() and d.is_dir()]
        require(choices, f"{path.parent} 下无检查点")
        path = max(choices, key=lambda d: int(d.name[5:]))
    return path.resolve(strict=True)


def build_policy(base, tokenizer, options):
    from lerobot.configs import PreTrainedConfig, PolicyFeature, FeatureType
    from lerobot.policies.xvla import XVLAConfig, XVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    config = PreTrainedConfig.from_pretrained(base, local_files_only=True, token=False)
    require(isinstance(config, XVLAConfig) and config.chunk_size == 30 and config.max_action_dim == 20,
            "需要官方 30×20 X-VLA Base 权重")
    config.action_mode = "auto"
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    config.device = "cuda"
    config.dtype = torch.float32
    config.push_to_hub = False
    camera_map = input_layout(config, options['cameras'], False)
    processor = PolicyProcessorPipeline.from_pretrained(
        base, config_filename="policy_preprocessor.json", local_files_only=True, token=False,
        overrides={"device_processor": {"device": "cuda"},
                   "tokenizer_processor": {"tokenizer_name": str(tokenizer)}})
    policy = XVLAPolicy.from_pretrained(base, config=config, local_files_only=True, token=False)
    policy.requires_grad_(options["tune"] == "full")
    if options["tune"] == "action":
        policy.model.transformer.requires_grad_(True)
    elif options["tune"] == "prompts":
        policy.model.transformer.soft_prompt_hub.requires_grad_(True)
    return policy, processor, camera_map


def plot_loss(run, step):
    """Regenerate a small plot at checkpoints, ignoring any abandoned steps after restart."""
    values = {}
    for log in sorted(run.glob("loss-from-*.csv"), key=lambda f: int(f.stem.split("-")[-1])):
        with log.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["loss"] and row["peak_mib"] and int(row["step"]) <= step:
                    values[int(row["step"])] = float(row["loss"])
    high = max(max(values.values()), 1e-8)
    points = " ".join(f"{30+740*k/step:.1f},{220-180*v/high:.1f}" for k, v in sorted(values.items()))
    (run / "loss.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 260">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f'<text x="30" y="22">Joint MSE | step {step} | last {values[step]:.5f} | max {high:.5f}</text>'
        f'<path d="M30 40V220H770" fill="none" stroke="#555"/>'
        f'<polyline points="{points}" fill="none" stroke="#06749f"/>'
        f'<text x="30" y="245">1</text><text x="770" y="245" text-anchor="end">{step}</text></svg>',
        encoding="utf-8")


def save(run, step, params, metadata, optimizer, sampler):
    parent = run / "checkpoints"
    parent.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".saving-", dir=parent))
    final = parent / f"step-{step:08d}"
    save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, tmp / "adapter.safetensors")
    (tmp / "recipe.json").write_text(json.dumps(dict(metadata, step=step), indent=2,
                                                 ensure_ascii=False), encoding="utf-8")
    torch.save(dict(optimizer=optimizer.state_dict(), sampler=sampler.get_state(),
                    cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), tmp / "trainer.pt")
    tmp.rename(final)
    print(f"checkpoint {final}", flush=True)
    plot_loss(run, step)


def predict_absolute(policy, batch, data):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch[STATE].is_cuda):
        prediction = policy.predict_action_chunk(batch).float().cpu()
    require(prediction.shape == (1, data.steps, 7) and torch.isfinite(prediction).all(),
            "预测必须是完整的七维动作块")
    return normalize(prediction, data.meta["action"], inverse=True)


@torch.inference_mode()
def evaluate(policy, processor, layout, data, count):
    require(data.valid, "没有完整的留出窗口，短片段可用 --predictions 逐帧评估")
    policy.eval()
    errors = []
    indices = torch.linspace(0, len(data.valid)-1, min(len(data.valid), count)).long().tolist()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        for n in indices:
            batch, target = data.batch([data.valid[n]], layout, processor)
            absolute = predict_absolute(policy, batch, data)
            errors.append((absolute - target).abs().mean((0, 1)))
    mae = torch.stack(errors).mean(0)
    return dict(zip(data.meta["names"], mae.tolist(), strict=True))


@torch.inference_mode()
def replay(policy, processor, layout, data, checkpoint, output):
    """Replay only current RGB and position. The shared scorer masks out-of-episode targets."""
    require(data.plan, "没有留出集，无法逐帧评估")
    horizon = data.plan["options"]["horizon"]
    policy.eval()
    device = next(policy.parameters()).device

    def factory():
        policy.reset()

        def step(frame):
            sample = {STATE: torch.from_numpy(frame[STATE]), "task": frame["task"]}
            for key in layout.values():
                sample[key] = torch.from_numpy(frame[key]).permute(2, 0, 1).float().div_(255)
            batch = data.inputs([sample], layout, processor)
            return predict_absolute(policy, batch, data)[0, :horizon].numpy()

        return step

    with destination(output, data.dataset.root, checkpoint) as root:
        (root / "plan.json").write_text(json.dumps(data.plan, ensure_ascii=False, indent=2), encoding="utf8")
        policies.run(data.dataset, data.plan, root / "predictions.jsonl", factory, images=True,
                     synchronize=torch.cuda.synchronize if device.type == "cuda" else None,
                     name="X-VLA", checkpoint=fingerprint(checkpoint, ("recipe.json", "adapter.safetensors")),
                     processor="xvla-single-arm-position-v1", device=str(device),
                     training_sources=data.plan["training_sources"])


def run(args):
    root = args.dataset.resolve(strict=True)
    base = (args.assets / "xvla-base").resolve(strict=True)
    tokenizer = (args.assets / "bart-large").resolve(strict=True)
    checkpoint = checkpoint_dir(args.checkpoint) if args.checkpoint else None
    run_dir = checkpoint.parent.parent if checkpoint else args.output.resolve()
    start = 0
    if checkpoint:
        saved = json.loads((checkpoint / "recipe.json").read_text(encoding="utf-8"))
        require("dataset_id" in saved["data"], "旧检查点缺少可验证的正式数据划分，请用新导出重新训练")
        start = saved["step"]
        options = saved["options"]
        if args.mode == "resume":
            require(checkpoint_dir(checkpoint.parent / "last") == checkpoint, "只能从最后一个完整检查点续训")
            require(args.steps > start, f"--steps 要大于已完成的 {start} 步")
    else:
        options = {k: vars(args)[k] for k in ("cameras", "holdout", "batch_size", "lr", "seed", "tune")}
        options["plan"] = policies.load_plan(args.plan) if args.plan else None
        if args.mode == "train":
            require(not run_dir.exists() and not any(run_dir.is_relative_to(p) for p in (root, base, tokenizer)),
                    "请使用新的独立输出目录，续训使用 resume")
    data = Windows(root, options["cameras"], 30, options["holdout"], plan=options["plan"])
    metadata = dict(options=options, data=data.meta, base=fingerprint(base, BASE_FILES),
                    tokenizer=fingerprint(tokenizer, TOKEN_FILES))
    if checkpoint:
        # CPU reductions can differ slightly between Windows and Linux. Reuse training statistics.
        for key in ("state", "action"):
            for field in ("mean", "scale"):
                actual = torch.tensor(data.meta[key][field])
                ref = torch.tensor(saved["data"][key][field])
                require(actual.shape == ref.shape and torch.allclose(actual, ref, atol=1e-6),
                        f"检查点 {key} {field} 统计不一致")
            data.meta[key] = saved["data"][key]
        require(saved == dict(metadata, step=start), "数据、基础模型、分词器或统计量与检查点不符")
    print(f"train windows={len(data.train)}, validation windows={len(data.valid)}, "
          f"tune={options['tune']}, batch={options['batch_size']}", flush=True)
    if args.mode == "check":
        return
    if args.mode == "evaluate":
        require(data.plan, "没有留出集，无法评估")
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "训练和离线评估需要支持 BF16 的 CUDA GPU")
    torch.manual_seed(options["seed"])
    sampler = torch.Generator().manual_seed(options["seed"])
    policy, processor, layout = build_policy(base, tokenizer, options)
    params = {k: v for k, v in policy.named_parameters() if v.requires_grad}
    if checkpoint:
        weights = load_file(checkpoint / "adapter.safetensors")
        require(weights.keys() == params.keys(), "检查点参数与微调模式不匹配")
        with torch.no_grad():
            for name, param in params.items():
                require(weights[name].shape == param.shape, f"{name} 维度不匹配")
                param.copy_(weights[name])
        del weights
    if args.mode == "evaluate":
        if args.predictions:
            replay(policy, processor, layout, data, checkpoint, args.predictions)
            print(f"已导出 {data.plan['evaluation_frames']} 帧预测 · {args.predictions}")
        else:
            print("held-out MAE", evaluate(policy, processor, layout, data, args.eval_samples))
        return
    groups = [{"params": [p for k, p in params.items() if k.startswith("model.vlm.") == vlm],
               "lr": options["lr"] * (0.1 if vlm else 1)} for vlm in (False, True)]
    optimizer = torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.95),
                                  weight_decay=0.01, foreach=False)
    if checkpoint:
        state = torch.load(checkpoint / "trainer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        sampler.set_state(state["sampler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        del state
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
    print(f"trainable={sum(v.numel() for v in params.values()):,}", flush=True)
    with (run_dir / f"loss-from-{start}.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(["step", "loss", "grad_norm", "peak_mib"])
        for step in range(start+1, args.steps+1):
            policy.train()
            if options["tune"] != "full":
                policy.model.vlm.eval()
            ids = torch.randint(len(data.train), (options["batch_size"],), generator=sampler)
            batch, target = data.batch([data.train[i] for i in ids.tolist()], layout, processor)
            batch["action"] = normalize(target, data.meta["action"]).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = policy(batch)
            require(math.isfinite(loss.item()), f"第 {step} 步 loss 无效")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
            require(norm.item() > 0 or step > 1, "首步梯度为零，请核对数据与训练模式")
            optimizer.step()
            peak = torch.cuda.max_memory_allocated() / 2**20
            writer.writerow([step, loss.item(), norm.item(), peak])
            log.flush()
            if step == start+1 or step % 10 == 0 or step == args.steps:
                print(f"{step}/{args.steps} loss={loss.item():.5f} grad={norm.item():.4g} "
                      f"peak={peak:.0f} MiB", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save(run_dir, step, params, metadata, optimizer, sampler)
        if data.valid:
            metrics = evaluate(policy, processor, layout, data, args.eval_samples)
            (run_dir / f"mae-{args.steps}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            print("held-out MAE", metrics)


if __name__ == "__main__":
    run(arguments())
