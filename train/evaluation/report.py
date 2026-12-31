"""A compact local comparison, with details retained in JSON and frame-level CSV."""
import html
import re


def text(value):
    return re.sub(r"([\\|\x60*_\[\]!~])", r"\\\1", html.escape(" ".join(str(value).split())))


def number(value):
    return "—" if value is None else f"{value:.6f}"


def markdown(report):
    plan = report["plan"]
    models = report["models"]
    group = "流程测试" if plan["mode"] == "test_only" else "按源录制留出"
    out = [f"# SymArm 离线动作评估 · {group}", ""]
    if plan["mode"] == "test_only":
        out += ["> 本页只验证评估程序，所有来源均为测试录制。不能据此判断模型效果。", ""]
    out += [f"{len(plan['evaluation_sources'])} 条源录制，{len(plan['evaluation_episodes'])} 个片段，"
            f"{plan['evaluation_frames']:,} 次预测。{plan['fps']} Hz，每次输出 {plan['options']['horizon']} 步。",
            "", "## 动作误差", "",
            "单位为 rad。首步对应当前行的未来目标。全窗口按有效动作计权，同一目标可在不同偏移上重复计分。"
            "源均值先对各源计算 MAE 再等权平均。", "",
            "|策略|首步 MAE|全窗口 MAE|全窗口 RMSE|前六轴 MAE|夹爪 MAE|源均值|有效动作|屏蔽尾步|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in models:
        s = m["overall"]
        values = [m["steps"][0]["mae_rad"], s["mae_rad"], s["rmse_rad"], s["arm_mae_rad"],
                  s["gripper_mae_rad"], m["source_macro_mae_rad"]]
        out.append(f"|{text(m['policy']['name'])}|" + "|".join(map(number, values)) +
                   f"|{s['actions']}|{m['masked']}|")
    title = "|策略|" + "|".join(map(text, plan["joint_names"])) + "|"
    out += ["", "## 各关节 MAE", "", title, "|---|" + "---:|"*7]
    for m in models:
        out.append(f"|{text(m['policy']['name'])}|" + "|".join(number(j["mae_rad"]) for j in m["joints"]) + "|")
    labels = "|".join(text(m["policy"]["name"]) for m in models)
    out += ["", "## 按预测步长比较 MAE", "", f"|相对步数|有效动作|{labels}|", "|---:|---:|"+"---:|"*len(models)]
    for i, step in enumerate(models[0]["steps"]):
        out.append(f"|{i}|{step['actions']}|" + "|".join(number(m["steps"][i]["mae_rad"]) for m in models) + "|")
    out += ["", "## 各任务 MAE", "", f"|任务|{labels}|", "|---|"+"---:|"*len(models)]
    for task in models[0]["tasks"]:
        out.append(f"|{text(task)}|" + "|".join(number(m["tasks"][task]["mae_rad"]) for m in models) + "|")
    out += ["", "## 推理时间", "",
            f"单位为 ms，超预算指严格超过 {report['budget_ms']:g} ms。只比较相同计时范围和设备的结果。"
            "未记录延迟的策略以横线表示。", "",
            "|策略|设备|范围|P50|P95|P99|超预算比例|", "|---|---|---|---:|---:|---:|---:|"]
    for m in models:
        info, lat = m["policy"], m["latency"]
        parts = [text(info[k]) for k in ("name", "device", "latency_scope")]
        parts.extend(number(lat[k]) if lat else "—" for k in ("p50_ms", "p95_ms", "p99_ms"))
        parts.append(f"{lat['over_budget_fraction']:.2%}" if lat else "—")
        out.append("|" + "|".join(parts) + "|")
    out += ["", "## 复核与复现", "",
            "|策略|检查点|处理器|首步误差最大的片段与帧|首步 MAE|", "|---|---|---|---|---:|"]
    for m in models:
        worst, info = m["worst_first"], m["policy"]
        out.append(f"|{text(info['name'])}|{text(info['checkpoint'])}|{text(info['processor'])}|"
                   f"{worst['episode_index']} / {worst['frame_index']}|{number(worst['first_mae_rad'])}|")
    out += ["", f"数据版本 {plan['dataset_id']}", "", f"评估计划 {plan['plan_id']}", "",
            "[逐帧首步目标和预测](frames.csv) · [完整数字、源划分和策略信息](report.json)", "",
            "这些开环误差衡量预测与示教指令的一致性。不能推断实机成功率、碰撞风险或连续控制表现。", ""]
    return "\n".join(out)
