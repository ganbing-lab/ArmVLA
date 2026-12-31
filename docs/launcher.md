# SymArm Windows 启动器

## 本地项目

在项目根目录双击 [SymArm.cmd](../SymArm.cmd)。它会在首次启动或启动器源码更新时编译根目录的 `SymArm.exe`，随后打开工作台。平时也可以直接双击根目录的 EXE。

- EXE 根据自身所在目录识别本地项目，使用这里的 `collect/ui/workbench.py`、`collect/config.yaml`、`dataset` 和 `output`。工作台代码由你通过 Git 更新，启动器不会用 GitHub 文件替换本地代码。
- 启动时按 `uv.lock` 和查看器依赖清单检查并补装依赖。复用项目的 `.venv` 和 `train/viewer/.venv`，保留额外开发包。已有环境仍使用原来的基础 Python。缺少环境时在本项目创建，已有同名目录但环境损坏时请先检查日志。
- 查看器安装失败不影响工作台启动。[转换环境](training.md)仍在 `train/.venv`，需要时可在 WebUI 确认安装。模型权重、外部仿真程序和设备驱动由用户另行准备。

## 单独分发

只把 `SymArm.exe` 复制到任意盘的可写空目录，例如 `E:\SymArm`，再双击。首次联网会下载 [ArmVLA 的 master](https://github.com/ganbing-lab/ArmVLA/tree/master)，安装环境并打开工作台。以后每次启动自动检查 GitHub 的提交号，按需更新工作台和依赖。运行中不切换版本，也不会替换 EXE。仅使用可信仓库。

更新时先核对下载包的提交号，再切换程序并实际检查工作台窗口。验证失败会回滚，切换中断会在下次启动时恢复。已有完整安装在网络不可用时仍能启动。更新保留配置、录制、标注和独立转换环境。

## 文件放在哪里

两种模式都以 EXE 所在的可写目录为准，C 盘也可以。想把环境和数据留在 E 盘，可将 EXE 放在 `E:\SymArm`，再在桌面创建快捷方式。启动器不会将安装位置改到用户的 AppData，也不会修改系统 PATH 或注册全局 Python。

安装时会校验官方 uv 压缩包和程序的 SHA-256。下载的基础 Python、uv、缓存、安装临时文件和日志都在 EXE 旁的 `.symarm` 中。本仓库的 Git 忽略规则覆盖各级目录下的 `.symarm/`、`.venv/`、`output/` 和 `SymArm.exe`。

| 相对 EXE 的路径 | 本地项目 | 单独分发 |
| --- | --- | --- |
| 工作台源码和配置所在目录 | `collect\` | `.symarm\app\collect\` |
| 默认录制目录 | `dataset\raw` | `.symarm\app\dataset\raw` |
| 标注、报告和虚拟录制 | `output` | `.symarm\app\output` |
| 工作台环境 | `.venv` | `.symarm\app\.venv` |
| 启动日志 | `.symarm\launcher.log` | `.symarm\launcher.log` |

使用已有录制时可在工作台「数据集」页浏览原 RAW 目录。接入设备前核对串口、舵机标定和相机配置。仅打开工作台不会连接硬件。

## 搬移与清理

- **保留现有环境和数据**时，关闭工作台和相关工具，备份配置、录制、标注和导出结果，再将整个文件夹连同 `.symarm` 和各级 `.venv` 一起移动。首次从新位置运行 EXE 时，启动器会使用随目录携带的 Python 和 uv，离线更新它创建的工作台和查看器环境入口。之后再更新桌面快捷方式。
- **只复制 EXE** 到空目录，会在新位置独立安装。已有的录制和配置仍留在原目录。
- 本地项目原有的外部 Python、独立转换环境、外部数据目录和手动填写的绝对路径不由启动器迁移。换电脑或盘符后请核对这些路径。
- 清理独立版前先备份数据，确认无误后可删除专用安装文件夹。本地项目目录含有源码和数据，请保留。旧版 `%LOCALAPPDATA%\SymArm` 中的文件不会自动迁移或删除。

## 构建和检查

支持 Windows 10/11 x64 和 .NET Framework 4.8。首次下载需要访问 GitHub 和 PyPI，无需管理员权限、预装 Git、Python 或 uv。根目录入口直接调用 .NET Framework 自带的 MSBuild 和 C# 编译器，无需运行 PowerShell 脚本或更改执行策略。也可在项目根目录手动构建，两处产物相同，均不提交到 Git。

```powershell
.\launcher\build.cmd
.\.venv\Scripts\python.exe -m unittest discover -s launcher -v
```

图标原稿是 [SymArm.xaml](../launcher/SymArm.xaml)。构建时会在 `output\icons` 生成透明圆角的 `SymArm.png` 预览和包含 16 到 256 像素共十个尺寸的 `SymArm.ico`，并把图标嵌入 EXE。分发时仍只需复制 `SymArm.exe`。

| 参数 | 效果 |
| --- | --- |
| `--offline` | 跳过联网检查和安装，使用已有环境 |
| `--repair` | 本地重装清单中的依赖，独立安装重新准备程序和两个受管环境 |
| `--check` | 执行准备流程并检查工作台和查看器，然后退出。可与上述任一参数组合 |

例如，以下命令验证本地项目能否离线运行。将路径改为 `.\output\launcher\SymArm.exe` 可检查该目录的独立安装。退出码 0 表示检查通过，2 表示该目录已有启动器或工作台在运行，其他非零值请查看启动日志。

```powershell
$check = Start-Process .\SymArm.exe -ArgumentList '--check','--offline' -Wait -PassThru
$check.ExitCode
```
