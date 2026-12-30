"use strict";
const $ = id => document.getElementById(id);
const report = JSON.parse($("report").textContent);
const fmt = (n, d = 2) => n == null ? "—" : n.toFixed(d);
const percent = n => n == null ? "—" : fmt(100 * n, 1) + "%";
const cn = {success: "成功", failure: "失败", unknown: "未标注"};
const scopes = {candidate: "训练候选", test: "流程测试", invalid: "异常录制"};
let scope = Object.keys(scopes).find(key => report.items.some(r => r.status === key));
let selected;
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function table(headers, rows) {
  if (!rows.length) return el("p", "当前没有符合条件的录制。", "empty");
  const t = el("table");
  const tr = t.createTHead().insertRow();
  for (const h of headers) tr.append(el("th", h));
  const body = t.createTBody();
  for (const cells of rows) {
    const row = body.insertRow();
    for (const cell of cells) {
      const td = row.insertCell();
      if (cell instanceof Node) td.append(cell);
      else td.textContent = cell;
      if (cell?.className === "wrap") td.className = "wrap";
    }
  }
  return t;
}
function bar(fraction) {
  const track = el("div", null, "rail"), fill = el("div");
  fill.style.width = 100 * fraction + "%";
  track.append(fill);
  return track;
}
function card(label, number, detail) {
  const box = el("div", null, "card");
  box.append(el("small", label), el("strong", number), el("p", detail));
  return box;
}
function spark(values) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const line = document.createElementNS(svg.namespaceURI, "polyline");
  svg.setAttribute("width", 124); svg.setAttribute("height", 32);
  const low = Math.min(...values), span = Math.max(...values) - low;
  line.setAttribute("points", values.map((v, i) => [i * 4, span ? 29 - 26 * (v - low) / span : 16].join(",")).join(" "));
  line.setAttribute("fill", "none"); line.setAttribute("stroke", "#008574"); line.setAttribute("stroke-width", "1.8");
  svg.append(line);
  return svg;
}
function details(row) {
  const box = $("details");
  box.hidden = !row;
  if (!row) return;
  box.replaceChildren(el("h2", row.source + "　" + row.task));
  for (const issue of [...row.errors, ...row.warnings]) box.append(el("div", issue, "warn"));
  if (row.status === "invalid") return;
  if (row.telemetry_source === "simulated") {
    box.append(el("p", "虚拟硬件录制 · 位置反馈、遥测和视频均为模拟数据。", "notice"));
  } else if (row.telemetry_source === "zero_fill") {
    box.append(el("p", "历史录制 · 速度、电流和负载使用零值补齐。", "notice"));
  }
  const near = row.nearest;
  box.append(el("p", "结果取自" + (row.annotated ? "人工标注" : "原始记录") +
    " · 同周期写完指令至读完反馈 P95 为 " + fmt(row.feedback_lag_p95_ms) + " ms" +
    (near ? " · 最近轨迹 " + near.source + "，RMS " + fmt(near.rms_rad, 4) + " rad" : "")));
  box.append(el("h3", "关节运动"), el("p", "角度单位 rad。曲线各自缩放，偏差为同周期反馈位置与目标的平均绝对差。"));
  const showPeaks = row.telemetry_source === "servo";
  const jointTable = el("div", null, "scroll");
  const headers = ["关节", "位置走势", "反馈范围", "目标范围", "累计行程", "偏差", "最大单步"];
  if (showPeaks) headers.push("峰速 rad/s", "峰值 mA", "峰值负载 %");
  jointTable.append(table(headers, row.joints.map(j => {
    const cells = [j.name, spark(j.trace_rad), fmt(j.min_rad, 3) + " 至 " + fmt(j.max_rad, 3),
      fmt(j.target_min_rad, 3) + " 至 " + fmt(j.target_max_rad, 3), fmt(j.travel_rad, 3),
      fmt(j.tracking_mae_rad, 4), fmt(j.max_step_rad, 4)];
    if (showPeaks) cells.push(fmt(j.peak_abs_velocity_rad_s), fmt(j.peak_abs_current_ma, 1), fmt(j.peak_abs_load_pct, 1));
    return cells;
  })));
  box.append(jointTable);
  if (!showPeaks) box.append(el("p", "非实测遥测，不展示速度、电流和负载峰值。"));
  const streams = el("div", null, "scroll");
  streams.append(table(["数据流", "样本", "均频 Hz", "最大间隔 ms", "覆盖率", "尺寸"],
    Object.entries(row.streams).map(([k, v]) => [k, v.count, fmt(v.mean_hz), fmt(1000 * v.max_gap_sec),
      percent(v.coverage), row.shape[k]?.join(" × ") || "—"])));
  box.append(el("h3", "时间同步"), streams);
}
function list() {
  const q = $("search").value.trim().toLowerCase(), f = $("filter").value;
  const rows = report.items.filter(r => r.status === scope && (r.source + r.task).toLowerCase().includes(q) &&
    (!f || (f === "review" ? r.errors.length + r.warnings.length : r.outcome === f)));
  if (!rows.includes(selected)) selected = rows[0];
  const t = table(["编号", "任务", "结果", "跨度 s", "周期", "20 Hz 帧 / 段", "复核提示"], rows.map(r => {
    const btn = el("button", r.source, r === selected ? "active" : "");
    btn.onclick = () => {selected = r; list();};
    const e = r.estimates["20"];
    return [btn, el("span", r.task || "—", "wrap"), el("span", cn[r.outcome],
      {success: "good", failure: "bad", unknown: "unknown"}[r.outcome]), fmt(r.duration_s), r.samples ?? "—",
      e ? e.frames + " / " + e.segments : "—", el("span", [...r.errors, ...r.warnings].join(" · ") || "—", "wrap")];
  }));
  $("episodes").replaceChildren(t);
  details(selected);
}
function render() {
  const data = report[scope];
  $("tabs").replaceChildren(...Object.entries(scopes).map(([key, label]) => {
    const btn = el("button", label + " " + (key === "invalid" ? report.invalid : report[key].sources),
      scope === key ? "active" : "");
    btn.onclick = () => {scope = key; $("search").value = $("filter").value = ""; render();};
    return btn;
  }));
  $("kpis").style.display = $("overview").style.display = scope === "invalid" ? "none" : "";
  $("alert").hidden = false;
  $("alert").textContent = scope === "test" ? "此处只统计测试轨迹，不计入正式候选或模型效果。" :
    scope === "invalid" ? "异常记录已从候选和测试统计中排除。请查看每条录制的原因。" :
    data.sources ? "候选已通过基础检查，是否用于训练仍需按任务结果、采集配置和完整回读决定。" : "暂无正式候选。请查看流程测试或异常录制。";
  $("ranges").hidden = !data?.sources;
  if (scope !== "invalid") {
    $("ranges").replaceChildren(el("h2", "关节活动范围"),
      el("p", "按采集配置分组。范围来自反馈位置，行程为各录制内的累计变化量。"));
    for (const cfg of data.coverage) {
      const group = el("details"), scroll = el("div", null, "scroll");
      scroll.append(table(["关节", "发生运动的录制", "最低 rad", "最高 rad", "跨度 rad", "行程 rad"],
        cfg.joints.map(j => [j.name, j.moving + " / " + cfg.sources, fmt(j.min_rad, 3),
          fmt(j.max_rad, 3), fmt(j.max_rad - j.min_rad, 3), fmt(j.travel_rad)])));
      group.append(el("summary", "配置 " + cfg.config_sha256.slice(0, 10) + " · " + cfg.sources + " 条录制"), scroll);
      $("ranges").append(group);
    }
    const count = data.outcomes;
    $("kpis").replaceChildren(
      card(scopes[scope], data.sources + " 条", data.tasks.length + " 个任务"),
      card("关节样本总跨度", fmt(data.seconds, 1) + " s", "每条末次反馈减首次反馈"),
      card("已知结果成功率", percent(data.success_rate), count.success + " 成功 · " + count.failure + " 失败 · " + count.unknown + " 未标注"),
      card("20 Hz 可用网格", data.rates["20"].frames.toLocaleString(), data.rates["20"].segments + " 个连续片段"));
    $("tasks").replaceChildren(table(["任务", "条数", "跨度 s", "已知结果", "成功率"],
      data.tasks.map(t => {
        const label = el("span", t.task, "wrap");
        label.append(bar(t.sources / data.sources));
        return [label, t.sources, fmt(t.seconds, 1), t.known, percent(t.success_rate)];
      })));
    const max = Math.max(1, ...Object.values(data.rates).map(r => r.frames));
    $("rates").replaceChildren(...Object.entries(data.rates).map(([key, r]) => {
      const row = el("div", null, "rate");
      row.append(el("b", key + " Hz"), bar(r.frames / max), el("span", r.frames + " 帧 / " + r.segments + " 段"));
      if (r.empty) row.title = r.empty + " 条轨迹无可用样本";
      return row;
    }));
  }
  list();
}
$("search").oninput = $("filter").onchange = list;
$("source").textContent = "RAW / " + report.name + "　·　" + report.total + " 条源录制";
$("note").textContent = (report.full_video ? "已对基础合格的 RAW 逐帧解码" : "RAW 仅检查视频头") +
  " · 未标注不计入成功率 · 无匹配标注 " + report.orphan_labels.length + " 条";
$("foot").textContent = "相似度按同组、同配置、同指令的 32 个等时关节姿态计算，均方根差不超过 " +
  report.similar_rad + " rad 时提示复核。时长、成功率和相似度均不代表策略能力。";
if (report.paired) {
  const p = report.paired;
  $("paired").hidden = false;
  if (p.error) {
    $("paired").append(el("h2", "LeRobot 对照失败"), el("p", p.error, "warn"),
      el("p", "请检查导出目录和版本。以上 RAW 统计仍然有效。"));
  } else {
    $("paired").append(el("h2", "LeRobot 对照 · 全部导出记录"),
    el("p", p.sources + " 条源录制 · " + p.segments + " 段 · " + p.frames + " 帧已读取 · " + p.issues.length + " 段异常 · " + p.unmapped.length + " 条源录制未导出。核对表格和视频头，完整回读需另行执行。"));
    if (p.unmapped.length) $("paired").append(el("p", "未导出 · " + p.unmapped.join("、"), "warn"));
    for (const issue of p.issues) $("paired").append(el("p", issue.source + " #" + (issue.segment + 1) + " " + issue.errors.join(" · "), "warn"));
  }
}
render();
