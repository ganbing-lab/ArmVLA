"use strict";
const $ = (id) => document.getElementById(id);
const fmt = (v, n = 4) => Number(v).toFixed(n);
const paths = {
  database: "M4 5a8 3 0 1 0 16 0 8 3 0 1 0-16 0v14a8 3 0 0 0 16 0V5M4 12a8 3 0 0 0 16 0",
  convert: "M4 7h16l-4-4m4 14H4l4 4M4 7l4 4m12 6-4-4",
  keys: "M2 5H22V19H2ZM6 9h.2M10 9h.2M14 9h.2M18 9h.2M6 12h.2M10 12h.2M14 12h.2M18 12h.2M8 15h8",
  shield: "M12 2l8 3v6q0 7-8 11-8-4-8-11V5ZM8 12l3 3 5-6",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6",
  check: "M4 12l5 5L20 6",
  minus: "M6 12h12",
  x: "M6 6l12 12M18 6L6 18",
  split: "M3 4h18v16H3ZM12 4v16",
  video: "M3 6h12v12H3ZM15 10l6-3v10l-6-3",
  wave: "M2 12h5l3-9 4 18 3-9h5",
  table: "M3 4h18v16H3ZM3 10h18M3 15h18M10 4v16",
  prev: "M6 5v14M18 5L8 12l10 7Z",
  next: "M18 5v14M6 5l10 7-10 7Z",
  play: "M7 4l12 8-12 8Z",
  pause: "M6 5h4v14H6ZM14 5h4v14h-4Z",
};
function icon(name) {
  return (
    '<svg viewBox="0 0 24 24" fill="' +
    (["prev", "next", "play", "pause"].includes(name) ? "currentColor" : "none") +
    '" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[name] +
    '"/></svg>'
  );
}
document.querySelectorAll("[data-icon]").forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok)
    throw Error((await response.json().catch(() => ({}))).error || "请求失败 " + response.status);
  return response;
}
const get = async (url, opts) => (await request(url, opts)).json();
let hideToast;
function notify(text, good = false) {
  clearTimeout(hideToast);
  $("toast").textContent = text;
  $("toast").className = good ? "success" : "";
  $("toast").hidden = false;
  hideToast = setTimeout(() => ($("toast").hidden = true), 3500);
}
const outcomes = { unknown: "未标注", success: "成功", failure: "失败" };
const camerasPerPage = 4;
const cameraTitle = (c) => (c === "chest" ? "胸口" : c === "wrist" ? "腕部" : c);
const part = (data, i) =>
  data.clips.filter((x) => x.source === data.clips[i].source).length > 1
    ? " · 片段 " + (data.clips[i].segment + 1)
    : "";
const pad = (n) => String(n).padStart(2, "0");
function stamp(seconds) {
  const ticks = Math.round(seconds * 100);
  return pad(Math.floor(ticks / 6000)) + ":" + pad(Math.floor(ticks / 100) % 60) + "." + pad(ticks % 100);
}
let catalog,
  data,
  episode = -1,
  mode = "lr",
  pos = 0,
  wanted = 0,
  playing = false;
let generation = 0,
  activeRequest,
  feeds = [],
  plots = [],
  focus = -1,
  saving = false;
const current = () => catalog.clips[episode];
const api = (path) => "/api/" + catalog.instance + "/" + path;
// Native lazy loading prefetches many screens of short segments. Keep requests
// scoped to the visible sidebar and discard old instance URLs on a switch.
const thumbnails = new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    if (!isIntersecting || !target.isConnected || !target.dataset.src) continue;
    thumbnails.unobserve(target);
    target.src = target.dataset.src;
  }
});
function stopThumbnails() {
  thumbnails.disconnect();
  for (const img of $("clips").querySelectorAll("img")) {
    delete img.dataset.src;
    if (!img.complete) img.removeAttribute("src");
  }
}
function list() {
  const clips = catalog.clips;
  const query = $("search").value.trim().toLowerCase(),
    filter = $("filter").value;
  const unique = new Map(clips.map((c) => [c.source, c.label.outcome]));
  const done = [...unique.values()].filter((x) => x !== "unknown").length;
  $("progress").textContent = done + " / " + unique.size;
  $("track").firstElementChild.style.width = (100 * done) / unique.size + "%";
  $("summary").textContent =
    unique.size + " 条源轨迹 · " + clips.reduce((n, c) => n + c.count, 0).toLocaleString() + " 帧";
  $("total").textContent = clips.length;
  stopThumbnails();
  $("clips").replaceChildren();
  clips.forEach((c, i) => {
    if ((filter && filter !== c.label.outcome) || !(c.display_name + c.task).toLowerCase().includes(query)) return;
    const btn = el("button", null, i === episode ? "active" : "");
    btn.onclick = () => select(i);
    btn.title = c.display_name + part(catalog, i);
    const img = el("img");
    img.alt = "";
    if (c.count) {
      img.dataset.src = api("frame/") + i + "/raw/0/0";
      thumbnails.observe(img);
    }
    const info = el("div");
    info.append(
      el("small", "#" + c.source.split("_").at(-1) + part(catalog, i)),
      el("strong", c.task || c.source),
    );
    btn.append(img, info);
    if (c.test_only) btn.append(el("small", c.display_name, "testOnly"));
    const footer = el("span");
    footer.append(
      el("span", c.errors.length ? "质检异常" : c.count + " 帧", c.errors.length ? "failure" : ""),
      el("span", outcomes[c.label.outcome], "outcome " + c.label.outcome),
    );
    btn.append(footer);
    $("clips").append(btn);
  });
  if (!$("clips").children.length) $("clips").append(el("small", "没有符合条件的轨迹"));
}
function labels() {
  $("labels").hidden = false;
  document.querySelectorAll("[data-label]").forEach((btn) => {
    const active = btn.dataset.label === current().label.outcome;
    btn.classList.toggle("active", active);
    btn.classList.toggle("success", active && btn.dataset.label === "success");
    btn.classList.toggle("failure", active && btn.dataset.label === "failure");
    btn.setAttribute("aria-pressed", active);
    btn.disabled = saving || !data;
  });
}
async function save(outcome) {
  if (saving || !data || current().label.outcome === outcome) return;
  pause();
  const c = current();
  saving = true;
  labels();
  try {
    const record = await get(api("label/") + episode, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: c.source, outcome, updated: c.label.updated }),
    });
    for (const clip of catalog.clips) if (clip.source === c.source) clip.label = record;
    list();
    notify(c.source + " 已保存 · " + outcomes[outcome], true);
  } catch (err) {
    notify(err.message);
  } finally {
    saving = false;
    labels();
  }
}
function clearRequests() {
  generation++;
  activeRequest?.abort();
  activeRequest = null;
  pause();
}
async function select(i) {
  clearRequests();
  const token = generation;
  episode = i;
  data = null;
  pos = wanted = 0;
  focus = -1;
  const c = current();
  $("source").textContent = c.display_name + part(catalog, i);
  $("task").textContent = c.task || "无法读取轨迹";
  $("qstatus").textContent = c.errors.length ? "异常" : "基础检查通过";
  $("qstatus").className = c.errors.length ? "failure" : "";
  $("problem").hidden = !c.errors.length;
  $("problem").textContent = c.errors.join(" · ");
  $("player").hidden = $("plots").hidden = true;
  $("quality").disabled = true;
  list();
  labels();
  if (!c.count) {
    $("quality").disabled = false;
    return;
  }
  try {
    const series = await get(api("clip/") + i);
    if (generation !== token) return;
    data = series;
    $("player").hidden = $("plots").hidden = false;
    $("scrub").max = data.time.length - 1;
    $("scrub").value = 0;
    $("frame").textContent = "";
    $("clock").textContent = "读取中…";
    $("sync").textContent = data.cameras.length + " 路 · " + (data.fps ? data.fps + " Hz" : "原始周期");
    $("modes").hidden = !catalog.paired;
    const groups = [];
    if (data.cameras.length > camerasPerPage) {
      for (let start = 0; start < data.cameras.length; start += camerasPerPage) {
        const indices = data.cameras.slice(start, start + camerasPerPage).map((_, i) => start + i);
        if (indices.length > 1) {
          const label = "视角 " + (start + 1) + "–" + (start + indices.length);
          groups.push(new Option(label, indices.join(",")));
        }
      }
    }
    $("camera").replaceChildren(
      ...groups,
      new Option("全部视角", ""),
      ...data.cameras.map((c, j) => new Option(cameraTitle(c), j)),
    );
    $("camera").hidden = data.cameras.length === 1;
    labels();
    buildPlots();
    buildFeeds();
    $("quality").disabled = false;
  } catch (err) {
    notify(err.message);
  }
}
function buildFeeds() {
  clearRequests();
  $("feeds").replaceChildren();
  feeds = [];
  document.querySelectorAll("[data-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
    b.setAttribute("aria-pressed", b.dataset.mode === mode);
  });
  const selection = $("camera").value;
  const selected = selection ? new Set(selection.split(",").map(Number)) : null;
  data.cameras.forEach((c, j) => {
    if (selected && !selected.has(j)) return;
    for (const kind of mode === "both" ? ["raw", "lr"] : [mode]) {
      const figure = el("figure"),
        canvas = el("canvas"),
        badge = el("span", "", "stamp");
      const source = kind === "lr" ? "LeRobot" : "RAW";
      const caption = el("figcaption", cameraTitle(c) + " · " + source);
      figure.append(canvas, caption, badge);
      $("feeds").append(figure);
      feeds.push({ j, c, kind, canvas, badge });
    }
  });
  for (const option of $("signal").options) {
    const missing = data.fps && !data["lr_" + option.value];
    option.disabled = mode === "lr" && missing;
    if (option.disabled && $("signal").value === option.value) $("signal").value = "state";
  }
  const columns = mode === "both" && feeds.length === 4 ? 2 : Math.min(camerasPerPage, feeds.length);
  $("feeds").classList.toggle("multiRow", feeds.length > columns);
  $("feeds").style.setProperty("--cols", columns);
  if (feeds.length === 2 && mode !== "both") {
    $("feeds").style.gridTemplateColumns = feeds
      .map((f) => {
        const [w, h] = data.shape[f.c];
        return w / h + "fr";
      })
      .join(" ");
  } else $("feeds").style.gridTemplateColumns = "";
  render();
  seek(pos);
}
async function drawFrame(n) {
  const token = generation;
  const controller = (activeRequest = new AbortController());
  const group = feeds;
  let images = [];
  try {
    const response = await Promise.all(
      group.map((f) =>
        request(api("frame/") + [episode, f.kind, f.j, n].join("/"), { signal: controller.signal }).then(
          (r) => r.blob(),
        ),
      ),
    );
    images = await Promise.all(response.map((b) => createImageBitmap(b)));
    if (token !== generation || (!playing && n !== wanted && n !== pos)) return;
    group.forEach(({ canvas, c, kind, badge }, k) => {
      const img = images[k];
      if (canvas.width !== img.width || canvas.height !== img.height) {
        canvas.width = img.width;
        canvas.height = img.height;
      }
      canvas.getContext("2d").drawImage(img, 0, 0);
      badge.textContent =
        kind === "raw"
          ? "#" + data.frames[c][n] + " · " + fmt(data.camera_time[c][n], 3) + " s"
          : "#" + n + " · " + fmt(data.time[n], 3) + " s";
    });
    pos = n;
    render();
  } catch (err) {
    if (token === generation) {
      pause();
      wanted = pos;
      $("scrub").value = pos;
      notify("画面读取失败 · " + err.message);
    }
  } finally {
    images.forEach((im) => im.close());
    if (token === generation) {
      activeRequest = null;
      if (n !== wanted && pos !== wanted) drawFrame(wanted);
    }
  }
}
function seek(n) {
  if (!data) return;
  wanted = Math.min(data.time.length - 1, Math.max(0, Math.round(n)));
  if (!activeRequest) drawFrame(wanted);
}
let animation;
function pause() {
  if (playing) wanted = pos;
  cancelAnimationFrame(animation);
  playing = false;
  $("play").innerHTML = icon("play");
  $("play").setAttribute("aria-label", "播放");
}
function toggle() {
  if (!data) return;
  if (playing) {
    pause();
    return;
  }
  const begin = pos === data.time.length - 1 ? 0 : pos;
  const start = performance.now();
  playing = true;
  $("play").innerHTML = icon("pause");
  $("play").setAttribute("aria-label", "暂停");
  let next = begin;
  function tick(now) {
    if (!playing) return;
    const seconds = data.time[begin] + ((now - start) / 1000) * Number($("speed").value);
    while (next + 1 < data.time.length && data.time[next + 1] <= seconds) next++;
    if (wanted !== next) seek(next);
    if (next === data.time.length - 1 && pos === next && !activeRequest) {
      pause();
      return;
    }
    animation = requestAnimationFrame(tick);
  }
  animation = requestAnimationFrame(tick);
}
function buildPlots() {
  plots = [];
  $("plotRows").replaceChildren();
  data.names.forEach((name, j) => {
    if (focus !== -1 && focus !== j) return;
    const row = el("div", null, "plot" + (focus === j ? " focus" : ""));
    const btn = el("button", focus === j ? "‹ " + name : name === "gripper" ? "夹爪" : name.toUpperCase());
    btn.title = focus === j ? "显示所有关节" : "展开 " + name;
    btn.onclick = () => {
      focus = focus === j ? -1 : j;
      buildPlots();
      render();
    };
    const canvas = el("canvas");
    function slide(ev) {
      pause();
      const box = canvas.getBoundingClientRect();
      const t = ((ev.clientX - box.left) / box.width) * data.time.at(-1);
      let n = data.time.findIndex((v) => v >= t);
      if (n < 0) n = data.time.length - 1;
      if (n && t - data.time[n - 1] < data.time[n] - t) n--;
      seek(n);
    }
    canvas.onpointerdown = (e) => {
      canvas.setPointerCapture(e.pointerId);
      slide(e);
    };
    canvas.onpointermove = (e) => {
      if (canvas.hasPointerCapture(e.pointerId)) slide(e);
    };
    const a = el("span"),
      b = el("span"),
      nums = el("div");
    nums.append(a, b);
    row.append(btn, canvas, nums);
    $("plotRows").append(row);
    plots.push({ j, canvas, a, b });
  });
  $("ticks").replaceChildren(
    ...Array.from({ length: 6 }, (_, i) => el("span", fmt((i * data.time.at(-1)) / 5, 1) + "s")),
  );
}
function plotSeries() {
  const field = $("signal").value;
  const telemetry = field !== "state";
  $("plots").classList.toggle("telemetry", telemetry);
  $("primary").textContent = telemetry ? (mode === "lr" ? "LeRobot" : "RAW") : "实测位置";
  const exported = Boolean(data["lr_" + field]);
  if (telemetry && mode === "both" && !exported) $("primary").textContent = "RAW · 未导出";
  $("secondary").hidden = telemetry && (mode !== "both" || !exported);
  $("secondary").textContent = telemetry ? "LeRobot" : "目标位置";
  const keys = telemetry ? [field] : ["state", "action"];
  const lines = [];
  if (mode !== "lr") lines.push(...keys.map((key) => data[key]));
  if (mode !== "raw" && exported) lines.push(...keys.map((key) => data["lr_" + key]));
  return {field, telemetry, lines};
}
function trace(plot, {field, telemetry, lines}) {
  const { j, canvas, a, b } = plot,
    ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  const digits = field === "current" || field === "load" ? 1 : 3;
  a.textContent = fmt(lines[0][pos][j], digits);
  b.hidden = lines.length === 1;
  b.textContent = b.hidden ? "" : fmt(lines[1][pos][j], digits);
  const duration = data.time.at(-1) || 1;
  const x = (n) => (data.time[n] / duration) * (w - 2) + 1;
  const key = [w, h, ratio, mode, field].join("/");
  if (key !== plot.key) {
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    const base = (plot.base = document.createElement("canvas"));
    base.width = canvas.width;
    base.height = canvas.height;
    const ctx = base.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.strokeStyle = "#2c353f";
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    for (let i = 0; i <= 5; i++) {
      ctx.moveTo((i * (w - 2)) / 5 + 1, 0);
      ctx.lineTo((i * (w - 2)) / 5 + 1, h);
    }
    ctx.moveTo(0, h - 0.5);
    ctx.lineTo(w, h - 0.5);
    ctx.stroke();
    let lo = Infinity,
      hi = -Infinity;
    for (const line of lines)
      for (const point of line) {
        lo = Math.min(lo, point[j]);
        hi = Math.max(hi, point[j]);
      }
    const span = Math.max(hi - lo, 0.01);
    const y = (v) => h / 2 - ((v - (hi + lo) / 2) / span) * (h - 7);
    if (focus === j) {
      ctx.fillStyle = "#96a2b1";
      ctx.font = "12px Consolas, monospace";
      for (let i = 0; i <= 4; i++) {
        const val = lo + ((hi - lo) * i) / 4;
        ctx.fillText(fmt(val, 3), 4, Math.max(12, y(val)));
      }
    }
    lines.forEach((points, l) => {
      ctx.beginPath();
      ctx.strokeStyle = telemetry && l === 1 ? "#81adff" : ["#53dfc3", "#ffb460", "#81adff", "#ee93d5"][l];
      ctx.lineWidth = l > 1 ? 1 : 1.55;
      ctx.setLineDash(l > 1 ? [1, 5] : l === 1 ? [5, 3] : []);
      points.forEach((p, n) => {
        if (n === 0 || (data.time[n] - data.time[n - 1] > data.gap_limit && !data.fps))
          ctx.moveTo(x(n), y(p[j]));
        else ctx.lineTo(x(n), y(p[j]));
      });
      ctx.stroke();
    });
    plot.key = key;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(plot.base, 0, 0);
  ctx.fillStyle = "#f6faffd9";
  ctx.fillRect(Math.round(x(pos) * ratio), 0, 1.5 * ratio, canvas.height);
}
function render() {
  if (!data) return;
  $("clock").innerHTML = "<b>" + stamp(data.time[pos]) + "</b> / " + stamp(data.time.at(-1));
  $("frame").textContent = pos + 1 + " / " + data.time.length;
  $("scrub").value = pos;
  $("delay").textContent =
    (data.fps ? "未来一步" : "同周期") +
    " · 指令相对反馈 " +
    fmt((data.command[pos] - data.feedback[pos]) * 1000, 1) +
    " ms";
  const series = plotSeries();
  plots.forEach((plot) => trace(plot, series));
}
function table(headers, rows) {
  const tbl = el("table");
  for (const [i, vals] of [headers, ...rows].entries()) {
    const tr = el("tr");
    for (const v of vals) tr.append(el(i ? "td" : "th", v));
    tbl.append(tr);
  }
  return tbl;
}
function modal(title, ...nodes) {
  pause();
  $("heading").textContent = title;
  $("details").replaceChildren(...nodes);
  $("modal").showModal();
}
function quality() {
  const c = current();
  const nodes = [
    el("h3", c.errors.length ? "检查异常" : "基础检查通过", c.errors.length ? "failure" : "success"),
  ];
  nodes.push(el("p", c.display_name + part(catalog, episode)));
  if (c.test_only) nodes.push(el("p", "此条目仅用于测试流程，不参与正式训练。"));
  for (const issue of c.errors) nodes.push(el("p", issue, "failure"));
  if (data) {
    nodes.push(
      table(
        ["信号", "样本数", "均频 Hz", "最大间隔 ms", "关节覆盖率"],
        Object.entries(data.streams).map(([name, v]) => [
          name,
          v.count,
          fmt(v.mean_hz, 2),
          fmt(v.max_gap_sec * 1000, 2),
          v.coverage == null ? "—" : fmt(v.coverage * 100, 2) + "%",
        ]),
      ),
    );
    nodes.push(el("p", "已检查配置摘要、训练候选资格、关节范围、遥测与位置逐行对齐、采样间隔、覆盖率和视频文件头。画面按需解码。"));
    if (data.fps)
      nodes.push(
        el(
          "p",
          "已核对 " +
            c.count +
            " 个网格点的任务、段边界、已导出观测和未来一步动作。需要逐帧核对时，请使用「数据集转换」中的「完整验证」。",
        ),
      );
  }
  const files = el("details");
  files.append(
    el("summary", "数据目录与标注位置"),
    el("p", "数据目录名 · " + catalog.name),
    el("p", "标注文件 · " + catalog.labels),
  );
  nodes.push(
    el("h3", "任务结果 · " + outcomes[c.label.outcome]),
    el("p", "标注按源轨迹保存，同源各片段共享。数据质量与任务成败分别判定。"),
    files,
  );
  modal("质量检查", ...nodes);
}
function telemetryTable(n) {
  const fields = ["velocity", "current", "load"];
  const heads = ["关节", "角速度 rad/s", "电流 mA", "负载 %"];
  if (data.fps) heads.push("LR 角速度", "LR 电流", "LR 负载");
  return table(heads, data.names.map((name, j) => {
    const read = (prefix) => fields.map((field) =>
      data[prefix + field] ? fmt(data[prefix + field][n][j], 6) : "未导出");
    return [name, ...read(""), ...(data.fps ? read("lr_") : [])];
  }));
}
function values() {
  const n = pos;
  const rows = data.names.map((name, j) => {
    const s = data.state[n][j],
      a = data.action[n][j];
    const result = [name, fmt(s, 6), fmt(a, 6)];
    if (data.fps) {
      const ls = data.lr_state[n][j],
        la = data.lr_action[n][j];
      result.push(
        fmt(ls, 6),
        fmt(la, 6),
        Math.max(Math.abs(ls - Math.fround(s)), Math.abs(la - Math.fround(a))).toExponential(1),
      );
    }
    return result;
  });
  const heads = ["关节", "RAW 状态", "RAW 指令"];
  if (data.fps) heads.push("LR 状态", "LR 动作", "最大差值");
  modal(
    "逐帧数值 · " + (n + 1) + " / " + data.time.length,
    el(
      "p",
      "RAW 时刻 " +
        fmt(data.grid[n], 6) +
        " s　编码器 " +
        fmt(data.feedback[n], 6) +
        " s　指令 " +
        fmt(data.command[n], 6) +
        " s",
    ),
    table(heads, rows),
    el(
      "p",
      data.fps
        ? "单位 rad。最大差值按 float32 比较。并排时实线和虚线为 RAW，蓝色和粉色点线为 LeRobot。"
        : "单位 rad。指令为本控制周期实际发出的目标。",
    ),
    el("h3", current().test_only ? "流程测试数据 · 遥测不可用于正式训练" : "同周期实测 · 负载为舵机相对值"),
    telemetryTable(n),
    table(
      ["相机", "RAW 帧索引", "采集时间 s", "相对网格 ms"],
      data.cameras.map((c) => [
        c,
        data.frames[c][n],
        fmt(data.camera_time[c][n], 6),
        fmt(1000 * (data.camera_time[c][n] - data.grid[n]), 2),
      ]),
    ),
  );
}
$("quality").onclick = quality;
$("values").onclick = values;
$("keys").onclick = () =>
  modal(
    "快捷键",
    table(
      ["操作", "按键"],
      [
        ["播放 / 暂停", "空格"],
        ["逐帧后退 / 前进", "← / →"],
        ["首帧 / 末帧", "Home / End"],
        ["关闭对话框", "Esc"],
      ],
    ),
    el("p", "点击关节名可展开单条曲线。点击或拖动曲线可定位到对应画面。"),
  );
$("close").onclick = () => $("modal").close();
$("play").onclick = toggle;
$("prev").onclick = () => {
  pause();
  seek(wanted - 1);
};
$("next").onclick = () => {
  pause();
  seek(wanted + 1);
};
$("scrub").oninput = (e) => {
  pause();
  seek(+e.target.value);
};
$("speed").onchange = () => {
  if (playing) {
    pause();
    toggle();
  }
};
$("signal").onchange = render;
$("camera").onchange = buildFeeds;
$("search").oninput = $("filter").onchange = list;
document.querySelectorAll("[data-mode]").forEach(
  (btn) =>
    (btn.onclick = () => {
      mode = btn.dataset.mode;
      buildFeeds();
    }),
);
document.querySelectorAll("[data-label]").forEach((btn) => (btn.onclick = () => save(btn.dataset.label)));
document.addEventListener("keydown", (e) => {
  if (
    !data ||
    $("modal").open ||
    $("analysisPanel").open ||
    $("conversion").open ||
    e.altKey ||
    e.ctrlKey ||
    e.metaKey ||
    e.target.matches("select,input[type=text],#search")
  )
    return;
  if (e.code === "Space") toggle();
  else if (e.key === "ArrowLeft") $("prev").click();
  else if (e.key === "ArrowRight") $("next").click();
  else if (e.key === "Home" || e.key === "End") {
    pause();
    seek(e.key === "Home" ? 0 : data.time.length - 1);
  } else return;
  e.preventDefault();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
window.addEventListener("resize", render);

let options, busy = false, action = "convert", pollTimer;
const sourceBoxes = () => [...$("sourceList").querySelectorAll("input")];
const checked = () => sourceBoxes().filter((box) => !box.disabled && box.checked).map((box) => box.value);

const selectedSignals = () => [...$("signals").querySelectorAll("input:checked")].map((box) => box.value);

function updateForm() {
  const selected = new Set(checked());
  const count = selected.size;
  $("dimension").textContent = 7 * (1 + selectedSignals().length) + " 维观测";
  $("testNotice").hidden = !options.sources.some((s) => selected.has(s.source) && s.test_only);
  const rate = $("fps").value;
  const estimates = options.sources.filter((s) => selected.has(s.source)).map((s) => s.estimates[rate]);
  const frames = estimates.reduce((n, item) => n + item.frames, 0);
  const segments = estimates.reduce((n, item) => n + item.segments, 0);
  const empty = estimates.some((item) => !item.frames);
  $("estimate").classList.toggle("split", empty || segments > count);
  $("estimate").textContent = !count ? "" : empty ? "部分轨迹无可用样本，请调整帧率或选择。" :
    "预计 " + frames.toLocaleString() + " 帧 · " + segments + " 段" +
    (segments > count ? " · 有时间点超出对齐容差，训练序列会在缺口处分段。" : " · 轨迹连续");
  $("selection").textContent = "已选 " + count + " / " + options.sources.length + " 条 RAW";
  const parts = [options.root, $("group").value.trim(), $("exportName").value.trim()];
  $("outputPath").textContent = parts.filter(Boolean).join(options.root.includes("\\") ? "\\" : "/");
  const create = action === "convert";
  $("exportName").required = create;
  $("createFields").hidden = !create;
  $("verifyFields").hidden = create;
  $("installNotice").hidden = !options.setup;
  $("startJob").textContent = create ? "转换并快检" : "开始完整验证";
  $("jobHint").textContent = create ? "逐行核对数据，抽查视频首、中、尾。训练前建议完整验证。" :
    options.datasets.length ? "验证期间可以继续浏览。" : "还没有可验证的数据集。";
  $("startJob").disabled = busy || (options.setup && !$("install").checked) ||
    (create ? empty || !count || !$("exportName").value.trim() : !$("verifyTarget").value);
  document.querySelectorAll("[data-action]").forEach((button) =>
    button.setAttribute("aria-pressed", button.dataset.action === action));
}

function pick(all, includeTests = true) {
  sourceBoxes().forEach((box, i) => {
    const c = options.sources[i];
    box.disabled = c.errors.length > 0 || !c.count || ($("onlySuccess").checked && c.label.outcome !== "success");
    box.checked = !box.disabled && all && (includeTests || !c.test_only);
  });
  updateForm();
}

function prepareForm() {
  $("sourceList").replaceChildren();
  for (const c of options.sources) {
    const row = el("label");
    const box = el("input");
    box.type = "checkbox";
    box.value = c.source;
    const info = el("strong", c.task || "无任务描述");
    info.append(el("small", c.display_name, c.test_only ? "testOnly" : ""));
    row.append(box, info, el("span", c.errors.length ? "质检异常" : c.count + " 帧",
      c.errors.length ? "failure" : ""), el("span", outcomes[c.label.outcome], c.label.outcome));
    row.title = c.errors.join(" · ");
    $("sourceList").append(row);
  }
  $("exportName").value = "armvla_" + new Date().toLocaleDateString("sv-SE").replaceAll("-", "") +
    "_" + new Date().toTimeString().slice(0, 8).replaceAll(":", "");
  $("install").checked = false;
  pick(true, false);
}

function jobError(message) {
  $("jobError").textContent = message;
  $("jobError").hidden = !message;
}

function showStatus(job) {
  $("jobReport").hidden = job.status === "idle";
  if ($("jobReport").hidden) return;
  $("jobLog").hidden = !job.log.length;
  $("stage").textContent = job.stage + (job.status === "running" ? " · 可关闭面板继续浏览" : "");
  $("stage").className = job.status === "failed" ? "failure" : "";
  $("jobPath").textContent = job.path;
  $("amount").textContent = job.total ? job.done + " / " + job.total + " 帧" : "";
  $("meter").hidden = job.status !== "running";
  if (job.total) {
    $("meter").max = job.total;
    $("meter").value = job.done;
  } else $("meter").removeAttribute("value");
  $("jobStats").hidden = !job.mode || job.status !== "running";
  $("codecMode").textContent = job.mode || "";
  $("rate").textContent = job.speed ? fmt(job.speed, 1) + " 帧/秒" : "—";
  const seconds = Math.ceil(job.eta);
  $("eta").textContent = job.speed
    ? seconds > 0 ? "约 " + Math.floor(seconds / 60) + " 分 " + pad(seconds % 60) + " 秒" : "收尾中"
    : "估算中…";
  const log = job.log.join("\n");
  if ($("jobLog").textContent !== log) {
    $("jobLog").textContent = log;
    $("jobLog").scrollTop = $("jobLog").scrollHeight;
  }
}

function setBusy(value, title = "数据集转换") {
  busy = value;
  $("settings").disabled = value;
  if (!value) $("convert").disabled = false;
  $("runAnalysis").disabled = value;
  $("fullVideo").disabled = value;
  const picker = $("dataset");
  picker.title = value ? "任务完成后可切换数据集" : "切换数据集";
  if (value && !picker.querySelector("[data-wait]")) {
    const hint = new Option("任务完成后可切换数据集", "");
    hint.disabled = true;
    hint.dataset.wait = "true";
    picker.append(hint);
  }
  if (!value) picker.querySelector("[data-wait]")?.remove();
  for (const item of picker.options) item.disabled = value && !item.selected;
  $("jobButton").textContent = title;
  updateForm();
}

async function refreshOptions() {
  options = await get(api("options"));
  const entries = options.datasets.map((key) => new Option("LeRobot · " + (key === "." ? options.root : key), key));
  $("dataset").replaceChildren(new Option("全部 RAW", ""), ...entries);
  $("dataset").value = options.current;
  $("verifyTarget").replaceChildren(...entries.map((e) => new Option(e.text, e.value)));
  if (options.current) $("verifyTarget").value = options.current;
  $("dataset").disabled = false;
}

async function loadCatalog() {
  clearRequests();
  catalog = await get("/api/catalog");
  mode = catalog.paired ? "lr" : "raw";
  $("filter").value = $("search").value = "";
  await select(0);
  await refreshOptions();
  $("convert").disabled = false;
  $("analysis").disabled = false;
  $("reportLink").hidden = true;
  $("analysisStatus").textContent = "";
}

function analysisStatus(job) {
  const done = job.status === "done";
  $("reportLink").hidden = !done;
  if (done) $("reportLink").href = "/api/report/" + job.id;
  $("analysisStatus").textContent = done ? "已保存 · " + job.path :
    job.status === "failed" ? job.log.at(-1) : "正在分析，可关闭面板继续浏览…";
}

$("analysis").onclick = () => {
  pause();
  $("analysisScope").textContent = "分析全部 RAW 录制和已有标注。" +
    (catalog.paired ? "同时对照当前 LeRobot 数据集 · " + catalog.name : "切换至 LeRobot 数据集可同时检查对照关系。");
  $("analysisPanel").showModal();
};
$("closeAnalysis").onclick = () => $("analysisPanel").close();
$("runAnalysis").onclick = () => submitJob({ action: "analysis", full: $("fullVideo").checked });

async function monitor(job) {
  clearTimeout(pollTimer);
  const analyzing = job.action === "analysis";
  if (analyzing) analysisStatus(job);
  else showStatus(job);
  if (job.status === "running") {
    setBusy(true, analyzing ? "数据集转换" : job.stage + "中…");
    if (analyzing) $("convert").disabled = true;
    pollTimer = setTimeout(async () => {
      try {
        await monitor(await get("/api/job"));
      } catch (err) {
        if (analyzing) $("analysisStatus").textContent = err.message + "，请刷新页面查看任务状态";
        else jobError(err.message + "，请刷新页面查看任务状态");
        setBusy(false, "重新连接");
      }
    }, 850);
    return;
  }
  if (analyzing) {
    if (!$("analysisPanel").open) notify("请在数据集分析中查看结果", job.status === "done");
  } else if (job.status === "done") {
    await loadCatalog();
    prepareForm();
    $("conversion").close();
    notify(job.log.findLast((line) => line.startsWith("通过 ·")) || "已切换数据集", true);
  } else if (job.status === "failed") {
    if (job.action === "open") list();
    await refreshOptions();
    if (!$("conversion").open) notify("任务失败 · 请打开数据集转换查看日志");
  }
  setBusy(false);
}

async function submitJob(params) {
  pause();
  jobError("");
  if (params.action === "open") {
    clearRequests();
    stopThumbnails();
  }
  if (params.action === "analysis") {
    $("reportLink").hidden = true;
    $("analysisStatus").textContent = "准备中…";
    $("convert").disabled = true;
  }
  setBusy(true, params.action === "analysis" ? "数据集转换" : "准备中…");
  try {
    const job = await get(api("job"), { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params) });
    await monitor(job);
  } catch (err) {
    setBusy(false);
    $("dataset").value = options.current;
    if (params.action === "open") list();
    if ($("analysisPanel").open) $("analysisStatus").textContent = err.message;
    else if ($("conversion").open) jobError(err.message);
    else notify(err.message);
  }
}

$("dataset").onchange = () => {
  if (busy) {
    $("dataset").value = options.current;
    return;
  }
  submitJob({ action: "open", key: $("dataset").value });
};
$("convert").onclick = async () => {
  pause();
  if (!busy) {
    try {
      await refreshOptions();
      prepareForm();
      jobError("");
      const job = await get("/api/job");
      if (job.status === "running") await monitor(job);
      else {
        setBusy(false);
        if (job.action !== "analysis") showStatus(job);
        else $("jobReport").hidden = true;
      }
    } catch (err) {
      notify(err.message);
      return;
    }
  }
  $("conversion").showModal();
};
$("closeJob").onclick = () => $("conversion").close();
$("pickAll").onclick = () => pick(true);
$("onlySuccess").onchange = () => pick(true, false);
$("pickNone").onclick = () => pick(false);
$("jobForm").oninput = updateForm;
document.querySelectorAll("[data-action]").forEach((btn) => {
  btn.onclick = () => {
    action = btn.dataset.action;
    jobError("");
    updateForm();
  };
});
$("jobForm").onsubmit = (e) => {
  e.preventDefault();
  if (busy || $("startJob").disabled) return;
  const params = { action, setup: $("install").checked };
  if (action === "convert") Object.assign(params, {
    sources: checked(), telemetry: selectedSignals(), successOnly: $("onlySuccess").checked, fps: Number($("fps").value),
    name: $("exportName").value.trim(), group: $("group").value.trim(),
  });
  else params.key = $("verifyTarget").value;
  submitJob(params);
};

loadCatalog().then(async () => {
  const job = await get("/api/job");
  if (job.action === "analysis") analysisStatus(job);
  if (job.status === "running") {
    prepareForm();
    await monitor(job);
  }
}).catch((err) => {
  $("task").textContent = "加载失败 · " + err.message;
});
