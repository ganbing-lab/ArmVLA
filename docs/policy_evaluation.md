# 统一离线策略评估

先固定数据版本、源录制划分和动作长度，再让不同模型对同一批观测输出七维绝对关节目标。评估只读本地数据，不会向设备发命令。它衡量模型与示教指令的一致性，不能据此宣称任务成功、碰撞安全或闭环可用。

## 先跑通流程

在项目根目录使用[查看器环境](dataset_viewer.md)或[训练环境](training.md)。输入应是本项目导出、经 `train.convert.validate` 完整回读的 LeRobot v3.0 目录。沿用项目的来源映射及每片段一个 Parquet 行组的格式。请保持输入不变，使用不同的新目录保存每次运行。命令不覆盖已有目录，报告放在数据集和计划目录之外。

现有三条历史示教只用于流程验证。替换成自己的数据目录后执行以下命令。

```powershell
$py = "train/viewer/.venv/Scripts/python.exe"
$ds = "output/fixture"
& $py -m train.evaluation plan --dataset $ds --test-only --horizon 16 --output output/plan
& $py -m train.evaluation score --dataset $ds --plan output/plan/plan.json --baseline hold --baseline trend --output output/benchmark
```

- `hold` 把当前七维位置重复 H 次。`trend` 按本段最近两个位置的差值线性外推，段首保持位置。两者只使用当前和历史反馈，外推结果不做物理限位处理，仅供离线对照。
- 打开 `output/benchmark/report.md` 比较动作、关节、步长、任务和推理时间。`frames.csv` 含每次预测的片段号、帧号、有效步数、首步七维目标与预测，便于回查。所有片段号、帧号及相对步数从零开始。
- `report.json` 包含完整计划、各源指标、各步有效数、模型声明和预测文件 SHA-256。基线同时写出 `hold.jsonl`、`trend.jsonl`，可拿来检查外部预测接口。

## 正式留出与训练分组

正式数据要在训练前固定计划。以下两种划分方式任选一种，手工留出时请替换示例来源 ID。

```powershell
& $py -m train.evaluation plan --dataset $ds --fraction 0.2 --seed 42 --horizon 16 --output output/fold
& $py -m train.evaluation plan --dataset $ds --holdout episode_001 --holdout episode_006 --output output/manual
```

1. 默认只选 `test_only=false` 的来源，全部为测试录制时拒绝建立正式计划。`--test-only` 只选测试来源，训练集为空。可重复传 `--task` 做语言指令精确筛选，同一来源的全部片段共同进出。
2. 自动划分按种子和来源 ID 的稳定摘要排序，默认留出 20%，至少要有两个来源，训练与留出各保留至少一个。小样本不保证任务均衡，按需用 `--holdout` 明确指定。显式留出全部来源时仅能评估已有策略。
3. `plan.json` 记录数据 ID、训练和评估源、片段索引、被排除来源、帧率、关节顺序、特征及图像尺寸。数据 ID 覆盖来源映射内容、关联的元数据、表格和视频文件。每次打开都会顺序计算文件摘要，大数据集耗时与字节数相关。计划、数据或预测版本不一致会拒绝比较。
4. `observations.jsonl` 每行只有当前向量、任务、片段号、帧号、片段内秒数和各路图像的相对文件路径与物理帧号。一个 MP4 可包含多段，不能直接拿片段内帧号读共享视频。外部推理应顺序读，进入新片段时清空历史、缓存和动作队列。

在[训练环境](training.md)中使用下面的分组入口。普通 `train.observations.load_training_dataset` 不知道留出计划。以下入口把训练片段 ID 传给官方 LeRobotDataset，并仅在这些片段上以 float64 计算已导出的观测向量和动作的逐关节均值与总体标准差。

```python
from train.evaluation.training import open_training_split
from train.observations import pack_observation

ds, stats = open_training_split("output/fixture", "output/fold/plan.json")
item = ds[0]
state = pack_observation(item, stats=stats)
targets = item["action"]
valid = ~item["action_is_pad"]
```

此例要求 `output/fixture` 已换成正式数据且计划有训练来源。请随检查点保存上述 `stats`、适配器版本和训练来源，推理时固定使用。整批导出的 `ds.meta.stats` 可能包括留出和测试片段。图像变换由模型处理器负责。需要拟合图像统计时也只使用训练来源。

## 接入模型

已微调的单臂 X-VLA 可直接读取本页生成的正式计划。选用 1 至 30 步的评估长度，训练时传 `--plan`，评估时传 `--predictions`。详见[训练与统一评分](xvla-training.md#4-统一离线评分)。基础模型测速文件 `chunks.jsonl` 是末端表示的模型输出，不能用于七维关节评分。

### 在 Python 里回放

下面的可运行示例使用双摄或多摄回放，并用当前位置产生预测，便于先检查接口。接入真实模型时在工厂外加载权重，在工厂内重置策略。每个片段调用一次工厂，每帧调用一次其返回的函数。

```python
import numpy as np
from train.evaluation.policies import load_plan, predict

path = "output/plan/plan.json"
plan = load_plan(path)
horizon = plan["options"]["horizon"]

def factory():
    def step(sample):
        for key, shape in plan["images"].items():
            assert list(sample[key].shape) == shape
        return np.tile(sample["observation.state"], (horizon, 1))
    return step

predict("output/fixture", path, "output/adapter", factory,
        name="rgb-hold", checkpoint="none", processor="rgb-test",
        device="CPU", training_sources=[])
```

- `sample` 提供 `task`、`timestamp`、`episode_index`、`frame_index` 和导出的 `observation.*`。向量为七维 float32，图像为 RGB、HWC、uint8。仅使用向量时可传 `images=False` 跳过解码。预测函数拿到当前帧的独立副本，没有动作真值。
- 预测须为数值型 NumPy 数组或嵌套列表，形状 `[H, 7]`，按计划的顺序输出弧度制绝对位置。先反归一化，再按模型约定还原相对关节增量。第七维为夹爪角度。段尾仍需返回 H 个有限预测，评分会自动屏蔽越界步。
- `training_sources` 声明参与本次模型训练的本地来源，必须是计划训练来源的子集。没有使用该数据集训练时传空列表。检查点和处理器字段请使用可追溯版本。框架能核对声明，无法证明外部训练过程无泄漏。
- 计时范围 `predict` 包括策略函数及其内部处理，不含视频解码、重置和文件写入。GPU 可传 `synchronize=torch.cuda.synchronize`，在起点前与终点前同步。含首帧冷启动，需记录同口径的设备与处理器。

### 从其他进程导入预测

```powershell
& $py -m train.evaluation score --dataset $ds --plan output/plan/plan.json --predictions output/adapter/predictions.jsonl --baseline hold --output output/compare
```

在另一套依赖环境里也可以直接写 UTF-8 JSONL。第一行是 `train.evaluation.policies.header` 定义的对象，可参考上述基线文件首行。保留 `format=symarm-predictions-v1`、`plan_id`、`joint_names`、`action=absolute_rad`，填写 `name`、`checkpoint`、`processor`、`device`、`training_sources` 和 `latency_scope`。不要在元数据中写凭据或私密路径。

其后每行含整数 `episode_index`、`frame_index` 和 `actions` 数组，顺序必须与观测文件完全相同。`latency_ms` 是可选的有限非负毫秒数，须全量提供或全部省略。可重复传入 `--predictions` 和 `--baseline`。缺行、多行、乱序、重复模型名、无效数值或形状不符均会取消整份报告。

## 指标定义

对长为 N 的片段，在帧 t 比较预测块第 k 步与同一片段的 `action[t+k]`，只保留 `0 ≤ k < min(H, N-t)`。数据转换时当前行已经对齐到下一控制目标，无需再次平移一帧。屏蔽逻辑与 LeRobot 的 `action_is_pad` 一致。每个片段重新开始计数。

- 首步 MAE 只用 k=0。全窗口 MAE 和 RMSE 按所有有效预测步和关节计算，同一目标可能在不同预测偏移上重复参与比较。源均值对各源的全窗口 MAE 等权平均，便于观察长短录制影响。没有样本的预测步返回 `null`。
- 前六轴与夹爪分别报告。按任务、来源和各步输出 MAE、RMSE 和峰值。延迟给出 P50、P95、P99、最大值和超预算比例。预算默认一个网格周期，可用 `--budget-ms` 修改，等于预算不计超时。
- 这些数值来自记录的观测序列，预测不会改变下一帧。下方基线验证未衡量模型在真实任务中的能力，也未进行实机闭环。不要把测试数据上的误差当作部署依据。

## 本次验证

在 Windows 上使用已安装的训练环境和轻量查看器环境。输入路径指向已有三条流程测试 RAW，输出只写入本任务工作树的 `output/`。

```powershell
& $trainPython -B -m train.convert.to_lerobot --input $raw --output output/fixture --fps 20 --cpu
& $trainPython -B -m train.convert.validate --input $raw --dataset output/fixture
& $py -B -m unittest discover -s train/tests -t train/tests -p test_evaluation.py -v
& $trainPython -B -m unittest discover -s train/tests -t train/tests -v
ruff check --no-cache train/evaluation train/tests/test_evaluation.py
git diff --check
```

- 完整训练环境 82 项通过，无跳过。轻量环境 16 项通过，涉及官方加载器的 1 项留给训练环境。采集环境缺少可选依赖，17 项按预期跳过。静态检查通过。
- 合成集用明确答案核对 MAE、RMSE、分源均值、夹爪、延迟与无效步。经真实转换器、官方加载器验证了只选一个训练来源的两个片段共 22 帧，留出来源 23 帧及测试来源不参与训练。验证内容还包括错误分组、重复或缺失预测、过期计划、共享视频偏移和失败时不发布。
- 三条现有 RAW 在 CPU 上导出并通过完整回读。执行上方 `plan --test-only`、两种基线及 RGB 适配器示例，2,357 次双摄回放、3 次策略重置。每个 16 步策略有 37,352 个有效动作、360 个屏蔽步。使用 `score` 分别导入适配器及两个基线 JSONL，再从 Parquet 按片段和帧号独立重算，逐项核对文件摘要、MAE、RMSE 和夹爪 MAE。保持当前位置与 RGB 示例的误差相同，全窗口 MAE 为 0.018099 rad，线性外推为 0.017893 rad。
