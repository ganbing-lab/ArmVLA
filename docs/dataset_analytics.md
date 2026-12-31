# 示教数据分析

在决定下一轮示教任务或转换帧率前，先看有效录制数、任务分布、关节覆盖和连续片段数。分析只读本地数据，可以离线运行。无需启动查看器、连接相机或控制机械臂。

## 生成并查看

沿用[查看器环境](dataset_viewer.md)或[训练环境](training.md)。从项目根目录运行，独立工作树请填入现有数据的绝对路径。

```powershell
$py = "train/viewer/.venv/Scripts/python.exe"
$raw = "dataset/raw"
& $py -m train.analytics --raw $raw --output output/overview
& $py -m train.analytics --raw $raw --labels output/annotations.json --full-video --dataset dataset/lerobot/pick/demo20 --output output/paired
```

第一条只检查 RAW 表格、元数据和视频头。第二条展示所有可选输入。没有标注或导出时省去对应参数。`--full-video` 对基础检查合格的 RAW 从头解码到尾，核对每帧尺寸、损坏标志与时间戳侧表行数。保持输入静止。输出须为输入数据目录之外的新路径，失败时不会留下半份报告。

- 双击 `index.html`，无需服务或网络。按训练候选、流程测试和异常录制切换。点击配置查看分组关节范围，点击编号查看各关节随时间变化、相机和反馈指标。搜索和结果筛选只影响下方明细。
- `episodes.csv` 使用带 BOM 的 UTF-8，每条录制一行，便于复核异常和分段。可能被当成公式的文本加单引号。原始字符串保留在 `summary.json`。
- `summary.json` 的 `version` 为 1。脚本可直接调用 `train.analytics.metrics.analyze(raw, labels=..., dataset=..., full_video=True)`。报告含指令、轨迹摘要和可能带本地路径的错误信息，不嵌入原视频，按采集资料管理。

## 读懂结果

| 指标 | 含义与使用边界 |
| --- | --- |
| 三个分组 | 复用查看器的 RAW v2 解析、时间覆盖、配置摘要与视频检查。发现的坏录制单列，`test_only` 单独汇总。候选仍需核对任务、转换预检和完整回读。 |
| 示教结果 | 每条 RAW 只计一次。标注必须属于同一 RAW 根，任务和录制标识都匹配才覆盖原始结果。无标识的旧数据只能按目录名与任务匹配，复用同名录制前需复核旧标注。已知结果成功率取成功数除以成功与失败之和，分母为零显示横线。 |
| 重采样 | 对 10、20、30 Hz 分别调用转换使用的时间匹配规则，统计有效帧、连续段和零帧录制。长动作窗口不能跨段拼接。片段较多时先查相机间隔、指令时序和覆盖率。 |
| 关节活动 | 同一配置摘要内汇总反馈角度最小值、最大值和逐条累计绝对行程。跨度大于 0.000001 rad 记作发生运动，微小抖动也可能计数。每条曲线独立缩放，不能以图高比较幅度。 |
| 控制和遥测 | 指令写完至反馈读完的 P95 以及同一周期位置与目标的平均绝对差反映采集时序和跟踪情况。这里使用同周期指令，训练动作采用对齐后的未来指令。仅实测遥测显示速度、电流和负载峰值。虚拟硬件和历史补零数据在录制详情中分别标识。 |
| 近似轨迹 | 同一分组、任务、配置、关节顺序和相机尺寸下，将时间归一到 32 个等间隔位置，计算七个关节的均方根差。最近轨迹不超过 `--similar-rad`（默认 0.02 rad）时提示复核。忽略图像、绝对时长和操作对象差异，不会自动去重。 |
| LeRobot 对照 | 可选。按来源映射核对所导出片段的时间、向量、任务和视频头。未导出来源单列。旧映射缺字段时会显示失败原因，保留 RAW 分析。完整视频与统计量回读请运行 `train.convert.validate`。 |

命令成功表示报告已生成。用于批处理时另外检查 `invalid`、`candidate.sources`、`orphan_labels` 和每条的 `warnings`。提供了配对数据时必须排除 `paired.error`，检查 `paired.issues` 和 `paired.unmapped`，后者可能来自有意按子集导出。RAW 按录制逐条处理，同组两两比较的计算量随数量平方增长。可选配对会一次加载该导出的对齐序列，超大数据可先按任务分批对照。

## 本次验证

在 Windows 上复用已有环境。以下命令的输入采用已有 RAW 和查看器标注，导出与报告只写入任务工作树的 `output/`，均不提交。

```powershell
& $py -B -m unittest discover -s train/tests -t train/tests -p test_analytics.py -v
& $trainPython -B -m unittest discover -s train/tests -t train/tests -v
& $trainPython -B -m train.convert.to_lerobot --input $raw --output output/fixture --fps 20 --cpu
& $trainPython -B -m train.convert.validate --input $raw --dataset output/fixture
& $py -B -m train.analytics --raw $raw --labels $labels --full-video --dataset output/fixture --output output/paired
ruff check --no-cache --select F,E9,B904,B023 train/analytics train/tests/test_analytics.py
node --check train/analytics/report.js
git diff --check
```

- 查看器环境 12 项专项测试、同步虚拟硬件主线后训练环境 80 项测试通过。采集环境未安装可选依赖，专项 12 项按预期跳过。静态检查通过。
- 现有三条均为测试数据。共 5,809 个关节周期，跨度合计约 118.0 秒。两条标注成功、一条失败，正式候选为零。10 Hz 估计 1,178 帧、3 段，20 Hz 为 2,357 帧、3 段，30 Hz 为 3,442 帧、98 段。新生成的 20 Hz 导出通过官方完整回读，对照无异常、无漏项。
- 浏览器验证了分组切换、空候选、结果筛选、编号搜索、关节范围和旧导出缺遥测单位的错误提示。另用同样的分析命令读取 30 秒虚拟录制和对应导出，599 帧配对通过。浏览器分别确认模拟与补零来源提示。未采集新数据，示教结果不代表模型成功率。
