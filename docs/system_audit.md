# 主线代码和架构审查

基线为 `master` 的 `1c175fe`。审查覆盖采集端、串口与仿真接口、录制与质检、RAW 查看器、LeRobot 转换与回读、训练观测拼接、网页查看器和 Windows CI。未合并的 Skydive 与 X-VLA 分支、外部 Arm-Sim 工程不在范围内。没有向硬件发送指令。

## 风险与修复

| 优先级 | 基线中的触发条件与后果 | 处理和回归位置 |
| --- | --- | --- |
| 高 | 模拟串口返回校验正确、状态正常的 65535。操控臂 13 号触发执行臂 3 号目标 3071。执行臂 3 号同类回复被当成 97.3896 rad 完整反馈发布。 | `ArmServos._remember_positions` 统一拒绝物理编码域外读数，保留 ID 和原因。操控臂缺样不发目标，执行臂缺样不发布。覆盖完整旋钮行程。 |
| 高 | 将 17 同时放入两臂清单后，模拟总线先收到关闭再收到使能。高层写接口也可给另一臂下发目标。NaN 目标会变成夹爪上限。 | 连接前在 `collect/services/arm_config.py` 验证两臂、标定、镜像和旋钮，写入前拒绝跨臂与非有限值。 |
| 高 | 滑块关闭扭矩失败后仍清除使能标志，断开时跳过重试。部分使能后回滚失败也被忽略。 | `ServoSliderTest` 单独记录未知状态，禁止写目标并支持重试，退出前保留连接或明确提示。使能前重新核对位置。见 `test_control_bounds.py`。 |
| 中 | J1、J2 标定往返各有 78 个刻度少 1 计数。 | 角度写入就近取整。覆盖执行臂全部允许刻度。相对旧版截断行为，部分目标可相差 1 计数。 |
| 中 | 删除同日最后一条再录制可能复用编号，旧成功标注仍通过「仅成功」筛选。 | 新 RAW、来源映射和标注共享 `recording_id`。任务指令或录制不符时不沿用标注。旧版双方都无标识时，仍需人工确认同名同指令数据的身份。 |
| 中 | 录制元数据或 ZIP 直接写入，失败会破坏原件。导出目标放进源目录会被自身遍历。异常回调晚于异常变量释放。 | 同目录临时文件完成后替换，保存前比对旧元数据，ZIP 置于 RAW 外，捕获异常文本并释放删除前的预览句柄。见 `test_raw_files.py`。 |
| 中 | 浏览 12 条双摄样本后 24 个解码器一直打开。后台任务线程启动失败会永久显示运行中。 | 每个目录缓存最近的 8 个解码器，重开复用时间索引。启动失败标记为可重试。见 `test_viewer.py`。 |
| 中 | 基线采集环境执行训练测试时 65 项跳过 47 项，CI 仍可成功。 | 新增独立 Python 3.13 数据集任务，先验证依赖导入，再跑完整训练测试和 JS 语法检查。 |

## 架构判断

- 保留 `SampleChannel` 的单录制者和停止屏障、最后发布 `meta.json` 的约定、临时目录发布转换结果以及按源记录分段的设计。关键路径已有故障测试。
- 采集、转换、查看器复用 `collect.timestamps.training_indices`。这保证口径一致，但同一个对齐错误也可能通过自验。新增链路测试宜用预先计算的独立样本真值验证。
- `train.viewer.data.prepare_source` 与 `train.convert.raw.inspect_episode` 仍分别编排质检。后续可提取无 PyAV 的表格检查层，同时保留查看器展示异常记录和转换器拒绝异常记录的区别。当前查看器按需解码，但仍常驻所有轨迹的数值序列。
- 镜像控制按现有设计先发送目标再读反馈，三次缺失触发故障。采集的 `max_step_rad` 仅用于录后质检。串口写成功不证明舵机已执行，实机扭矩、首次目标与当前位置的偏差、负载及停止响应均未实测。本轮未引入新的运动规划、限速策略或自动控制入口。

## 验证记录

在专用工作树、各自的独立解释器下运行，缓存和临时目录位于工作树的 `output`。以下数字按环境分别统计，重复执行的测试不叠加。

- 采集环境 `python -B -m unittest discover -s collect/tests -t collect/tests -v`，148 项通过。
- 训练环境 `python -B -m unittest discover -s train/tests -t train/tests -v`，68 项通过，无跳过。仅用采集依赖时同命令 18 项通过，50 项按依赖条件跳过。
- 查看器环境 `python -B -m unittest discover -s train/tests -t train/tests -p "test_viewer*.py" -v`，24 项通过。
- 三个环境分别执行 `uv pip check --python <解释器> --offline`，以及 `node --check train/viewer/app.js`、`ruff check --no-cache --select E9,F63,F7,F82,F841,B023,B904 collect train`、`git diff --check` 均通过。工作流 YAML 在本地解析，未触发远端 CI。
- 旧数据只读兼容性验证使用 `convert(raw, dst, fps=20, cpu=True)`、`load(raw, dst)`、`inspect_videos`、`validate(raw, dst)` 和 `load_training_dataset(dst)`。三条双摄旧示教得到 3 段、2357 帧。逐帧回读、动作窗口和统计量通过，训练加载器拒绝纯测试集。未修改原始示教或已有导出。
