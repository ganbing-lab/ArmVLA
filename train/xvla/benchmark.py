"""Measure whole, independent action chunks. No select_action queue or robot I/O."""
import json
from time import perf_counter

import numpy as np
import torch

from .inputs import observation


def latency(values):
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return dict(mean=float(np.mean(values)), p50=float(p50), p95=float(p95),
                p99=float(p99), maximum=max(values))


def measure(reader, preprocess, policy, camera_map, simulate_dual, *, start, warmup,
            iterations, stream, synchronize):
    """Separate dataset + preprocessing cost from synchronized policy latency."""
    model_ms, pipeline_ms = [], []
    expected = (1, policy.config.chunk_size, policy.config.action_feature.shape[0])
    with torch.inference_mode():
        for i in range(-warmup, iterations):
            index = start + max(i, 0)
            t0 = perf_counter()
            sample = reader.get_item(index)
            if int(sample["index"]) != index:
                raise ValueError(f"样本索引不符，期望 {index}")
            inputs = observation(sample, camera_map, simulate_dual)
            batch = preprocess(inputs)
            synchronize()
            t1 = perf_counter()
            chunk = policy.predict_action_chunk(batch)
            synchronize()
            t2 = perf_counter()
            raw = chunk.float().cpu()
            if raw.shape != expected or not torch.isfinite(raw).all():
                raise ValueError(f"第 {index} 帧输出应为 {expected} 且全部有限，实际 {raw.shape}")
            elapsed = (perf_counter() - t0) * 1000
            if i < 0:
                continue
            model_ms.append((t2 - t1) * 1000)
            pipeline_ms.append(elapsed)
            record = dict(index=index, episode_index=int(sample["episode_index"]),
                          frame_index=int(sample["frame_index"]), task=inputs["task"],
                          model_ms=model_ms[-1], pipeline_ms=elapsed, raw_chunk=raw[0].tolist())
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"{i+1}/{iterations} chunks", flush=True)
    return model_ms, pipeline_ms


def save_report(output, report, model_ms, pipeline_ms):
    report["model_ms"] = latency(model_ms)
    report["pipeline_ms"] = latency(pipeline_ms)
    # Plot every measurement, including spikes. Timing excludes all file writes.
    top = max(200, max(pipeline_ms))

    def points(values):
        return " ".join(f"{50 + 920*i/max(1, len(values)-1):.2f},{260-210*v/top:.2f}"
                        for i, v in enumerate(values))

    target = 260 - 210 * 200 / top
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" font-family="sans-serif">
<rect width="100%" height="100%" fill="white"/>
<text x="50" y="25" fill="#0369a1">Model P95 {report['model_ms']['p95']:.1f} ms</text>
<text x="300" y="25" fill="#b45309">Pipeline P95 {report['pipeline_ms']['p95']:.1f} ms</text>
<text x="615" y="25">Dashed line = 200 ms · Scale 0–{top:.1f} ms</text>
<path d="M50 50V260H970" fill="none" stroke="#64748b"/>
<path d="M50 {target}H970" stroke="#64748b" stroke-dasharray="4 4"/>
<polyline points="{points(pipeline_ms)}" fill="none" stroke="#b45309" stroke-width="2"/>
<polyline points="{points(model_ms)}" fill="none" stroke="#0369a1" stroke-width="2"/>
<text x="50" y="285">Chunk 1</text><text x="970" y="285" text-anchor="end">{len(model_ms)}</text>
</svg>"""
    (output / "latency.svg").write_text(svg, encoding="utf-8")
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (output / "report.json").write_text(result, encoding="utf-8")
    print(result)
