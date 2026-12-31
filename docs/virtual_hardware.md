# 虚拟硬件全链路回归

## 从工作台试用

1. 通过 [SymArm 启动器](launcher.md)打开工作台，选择「虚拟硬件测试」。首次试用可把时长设为 3 秒。
2. 勾选「仅测试采集与故障场景，跳过转换验证」，点「开始测试」。此模式不需要训练环境。日志提示「虚拟测试通过」时，舵机异常与相机中断是模拟的故障场景。
3. 进入「数据集」，点「最近虚拟录制」，再点「打开数据集 WebUI」回放。模拟结果保存在工作台根目录的 `output/virtual-<时间>/`，与正式录制分开。

要一起验证数据转换与回读，先安装[独立转换环境](training.md#安装独立环境)，再取消勾选上述选项并开始测试。独立版的工作台根目录在 EXE 旁的 `.symarm\app`，源码版则为仓库根目录。

## 运行

从命令行运行完整测试会覆盖串口协议、双臂镜像、录制、质检、CPU 转换、官方 LeRobot 回读、网页查看器的数据和预览接口以及训练过滤。默认 3 秒指虚拟传感器时长，实际耗时另计。测试在本机运行，不联网，不连接串口、相机或 Arm-Sim。

使用已有的 [采集环境](../README.md) 和 [独立训练环境](training.md)。在项目根目录执行，输出目录必须是新目录，建议使用 `output` 下的独立子目录。

```powershell
.venv/Scripts/python.exe -B -m collect.virtual --output output/virtual-demo
```

没有训练环境时加 `--capture-only` 仅验证采集与故障场景。如果两个解释器在其他工作树，直接调用对应路径。训练环境需要使用自身的解释器路径，不要传激活脚本。

```powershell
$collect = 'E:/ORCA/Arm/.venv/Scripts/python.exe'
$train = 'E:/ORCA/Arm/train/.venv/Scripts/python.exe'
& $collect -B -m collect.virtual --output output/virtual-long --seconds 30 --train-python $train
```

成功时退出码为 0 并生成 `report.json`。失败以非零退出，保留已有文件用于定位。再次运行请换新目录。`--seconds` 为 2 至 30 的整数。

| 输出 | 用途 |
| --- | --- |
| `raw/episode_*` | 正常的 RAW v2，带 7 维实际反馈、7 维目标、三组非零遥测、两路 MP4 和逐帧时间 |
| `faults/servo_status` | 模拟夹爪返回状态 0x20，确认三次缺失后锁定并保留首发原因 |
| `faults/camera_gap` | 腕部流少 12 个连续帧，检查时间戳中断拒收。两种异常都只保留失败现场，不发布 meta.json |
| `lerobot`、`validation.json` | 完整模式下的 20 Hz 数据集、回读、时序、查看器与训练过滤检查结果 |
| `report.json` | 汇总三种场景，采集模式下 conversion 为空 |

需要目视查看时在查看器环境运行以下命令。标注文件也与正式数据隔离。

```powershell
python -m train.viewer --raw output/virtual-demo/raw --dataset output/virtual-demo/lerobot --labels output/virtual-demo/labels.json --exports output/virtual-demo/exports
```

## 覆盖边界

- 读取仓库的标准双臂 ID、标定与镜像配置，覆盖端口和摄像头设置。虚拟总线创建前与实机共用 `validate_arms`，统一解析关节 ID 和钳位，拒绝重复映射旋钮。虚拟总线仅接受内存报文，检查 STS 包长、校验和、扭矩、关节集合，分块返回数据。输入包含旋钮回绕，反馈以有限步长跟随目标。合成电流和负载用于检查单位、方向和列顺序，不能代表真实接触。
- 正常路径按虚拟时钟驱动镜像单周期与相机写帧入口，运行真实写盘线程和 MP4 编码器。舵机故障场景另走镜像线程。未覆盖 USB 驱动、相机枚举、Tk 按钮、真实采集抖动或物理动力学。
- 两路图像采用不同尺寸和色块，带帧序号。独立时序检查以 50 Hz 控制、30 Hz 图像的已知时刻为基准，允许视频表六位小数的舍入。预览按色块和移动标记检查视角、首中尾帧与反向定位。检查 RAW 与 LeRobot 回读的 `recording_id` 一致且非空。正式训练入口必须拒绝整个模拟数据集。
- 正常模拟样本的 `test_only=true` 和 `telemetry_source=simulated` 在发布元数据之前写入。该标识与历史补零遥测分开。仅支持旧遥测枚举的工具会拒绝模拟数据，请用本分支的读取代码检查。

## 验证记录

同步主线 `fb5c759` 并统一配置校验后，重新执行以下检查。

- 采集解释器 `python -B -m unittest discover -s collect/tests -t collect/tests -v`，156 项通过。新增回归覆盖字符串 ID、缺省钳位、直接控制夹爪和旋钮重复映射。测试禁止调用真实串口、相机启动和仿真进程，覆盖生成重复性、异常拒收、旋钮回绕和已有目录保护。
- 训练解释器 `python -B -m unittest discover -s train/tests -t train/tests -v`，68 项通过。
- 上述完整命令分别使用 3 和 30 秒。3 秒得到 150 周期、每路 90 帧、59 个网格样本。30 秒得到 1500 周期、每路 900 帧、599 个网格样本。两次均通过回读和故障验证。
- `node --check train/viewer/app.js`、`git diff --check` 和变更 Python 文件的 `ruff check --no-cache --select E9,F63,F7,F82,F841,B023,B904` 通过。
