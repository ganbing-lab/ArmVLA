# SymArm Windows 启动器

**[下载 SymArm.exe（v1.0.0）](https://github.com/ganbing-lab/ArmVLA/releases/download/v1.0.0/SymArm.exe)**　·　[发布说明](https://github.com/ganbing-lab/ArmVLA/releases/tag/v1.0.0)　·　[SHA-256 校验文件](https://github.com/ganbing-lab/ArmVLA/releases/download/v1.0.0/SymArm.exe.sha256)

支持 Windows 10/11 x64 和 .NET Framework 4.8。首次安装需要访问 GitHub 和 PyPI。选择自己有写入权限的文件夹即可，无需管理员权限，也无需预装 Git、Python 或 uv。

| 你手头有 | 启动方法 | 工作台代码来源 |
| --- | --- | --- |
| 单个 `SymArm.exe` | 放进专用空文件夹，双击 EXE | 启动时从 GitHub 的 `master` 检查更新 |
| 完整项目源码 | 在项目根目录双击 `SymArm.cmd` | 直接使用本地代码，由你更新源码 |

## 下载与校验

在[发布页](https://github.com/ganbing-lab/ArmVLA/releases/tag/v1.0.0)的 **Assets** 中选择 `SymArm.exe` 即可。只想打开工作台时，无需下载或解压 `Source code`。

如需检查下载是否完整，将 `SymArm.exe.sha256` 与 EXE 放在同一文件夹，在该目录的 PowerShell 中运行以下命令。

```powershell
$actual = (Get-FileHash .\SymArm.exe -Algorithm SHA256).Hash
$expected = (Get-Content .\SymArm.exe.sha256 -TotalCount 1).Split(' ')[0]
if ($actual -and $actual -eq $expected) { "校验通过" } else { throw "校验失败，请勿运行" }
```

v1.0.0 发布附件 `SymArm.exe` 的 SHA-256 为 `728c62df0df1ff34a558bd257276b5ec273d7fb0078556aa426f5ad765cd151b`。本地重新编译的 EXE 可能有不同的校验值。

## 单独分发

1. 在任意盘新建一个可写的空文件夹，例如 `E:\SymArm`，把 EXE 放进去。C 盘也可以。若要从桌面启动且把环境留在 E 盘，请在桌面创建快捷方式。
2. 双击 `SymArm.exe`。窗口显示「独立安装」时，启动器会下载[工作台源码](https://github.com/ganbing-lab/ArmVLA/tree/master)，准备 Python、工作台和数据集查看器环境。完成后会自动打开工作台。
3. 首次试用可先做一次[虚拟硬件测试](virtual_hardware.md#从工作台试用)，再到「数据集」回放。只打开工作台不会连接机械臂。连接实机前请核对串口、舵机标定和相机配置。

**更新工作台**时，启动器核对下载包的提交号并在切换后检查工作台窗口。验证失败会回滚，中途退出后再次启动会尝试恢复。已有完整安装时可离线使用。配置、录制、标注和独立转换环境会保留。

**更新启动器**时，先关闭工作台与相关工具，再用[新版本](https://github.com/ganbing-lab/ArmVLA/releases)的 EXE 替换原目录中的同名文件，保留 `.symarm`。版本号 `v1.0.0` 属于启动器。工作台和依赖会随 `master` 更新，启动器本身需手动替换。

## 本地项目

双击仓库根目录的 [SymArm.cmd](../SymArm.cmd)。首次使用或更新项目后运行一次，脚本会按需编译根目录的 `SymArm.exe` 并打开工作台。平时可直接双击 EXE。

- 窗口显示「本地项目」时，启动器使用本地的 `collect/ui/workbench.py`、配置和数据，不会下载 GitHub 版本覆盖源码。
- 启动器按 `uv.lock` 和查看器依赖清单补装依赖，复用已有虚拟环境并保留额外开发包。若检测到同名目录但环境损坏，请先查看日志。
- 两种启动方式都会安装工作台的[服务器上传](upload.md)依赖。查看器暂时安装失败时仍可打开工作台。[完整转换环境](training.md#安装独立环境)需要单独准备，也可在 WebUI 中确认安装。模型权重、外部仿真程序和设备驱动需自行准备。

## 文件放在哪里

下表中的路径都从 `SymArm.exe` 所在目录算起。启动器将下载的基础 Python、uv、缓存、安装临时文件和日志放在 `.symarm` 中，目录不可写时会报错，不会转到 AppData 安装。安装时会校验 uv 压缩包和可执行文件的 SHA-256，不修改系统 PATH，也不注册全局 Python。

| 文件或目录 | 独立版 | 本地项目 |
| --- | --- | --- |
| 工作台根目录 | `.symarm\app` | EXE 所在目录 |
| 串口、相机和采集配置 | `.symarm\app\collect\config.yaml` | `collect\config.yaml` |
| 默认 RAW 录制 | `.symarm\app\dataset\raw` | `dataset\raw` |
| 默认标注、报告和虚拟录制 | `.symarm\app\output` | `output` |
| 工作台环境 | `.symarm\app\.venv` | `.venv` |
| 查看器环境 | `.symarm\app\train\viewer\.venv` | `train\viewer\.venv` |
| 按需安装的转换环境 | `.symarm\app\train\.venv` | `train\.venv` |
| 启动日志 | `.symarm\launcher.log` | `.symarm\launcher.log` |

在「数据集」页浏览其他 RAW 目录只会切换查看来源。要改采集保存位置，请修改配置文件里的 `output_dir`，相对路径从该配置文件所在目录算起。

使用「服务器上传」保存的连接配置和主机指纹单独放在 `%APPDATA%\SymArm`，详见[配置服务器](upload.md#配置服务器)。本仓库的 Git 忽略规则覆盖各级目录下的 `.symarm/`、`.venv/`、`dataset/`、`output/` 和 `SymArm.exe`。

## 搬移与清理

- **保留环境和数据**时，关闭工作台与相关工具，备份配置、录制、标注和导出结果，再移动整个文件夹，包括 `.symarm` 和各级 `.venv`。从新位置运行 EXE 时，启动器会使用随目录携带的 Python 和 uv，离线修复它创建的工作台和查看器环境路径。之后请更新桌面快捷方式。
- **只把 EXE 复制到空目录**会在新位置独立安装。原有录制和配置仍在旧目录。
- **换电脑或盘符**后，检查已有的外部 Python、独立转换环境、外部数据目录和手填的绝对路径。启动器不会迁移这些内容。
- **清理独立版**前请先备份数据。默认录制也在 `.symarm` 内，直接删除会一起丢失。确认备份后可删除专用安装文件夹。本地项目请保留源码和数据。旧版 `%LOCALAPPDATA%\SymArm` 中的文件不会自动迁移或删除。

## 启动排查

| 遇到的情况 | 处理方法 |
| --- | --- |
| 首次下载中断或依赖安装失败 | 点击「查看日志」，检查网络、磁盘空间和目录写入权限，恢复后点击「修复重试」。 |
| 提示工作台或启动器已在运行 | 先关闭该目录启动的工作台和相关窗口，再重新启动。 |
| 提示旧的 `build.ps1` 未签名 | 更新本地项目后双击根目录的 `SymArm.cmd`。新版直接使用 .NET Framework 自带的 MSBuild，无需更改 PowerShell 执行策略。 |
| 工作台可打开，数据集 WebUI 打不开 | 先确认所选 RAW 目录含有 `episode_*` 录制。若提示缺少查看器环境，联网重试或参考[查看器安装](dataset_viewer.md#启动)。 |

在 EXE 所在目录打开 PowerShell，可以按需运行以下命令。

| 命令 | 效果 |
| --- | --- |
| `.\SymArm.exe --offline` | 使用已有环境，跳过联网检查和下载。首次安装需联网。 |
| `.\SymArm.exe --repair` | 联网修复。本地项目重装清单中的依赖，独立版重新准备工作台和查看器环境。 |
| `.\SymArm.exe --check` | 检查工作台和查看器后退出，可与 `--offline` 或 `--repair` 组合。 |

例如，关闭工作台后，运行以下命令检查当前目录的安装能否离线使用。

```powershell
$check = Start-Process .\SymArm.exe -ArgumentList '--check','--offline' -Wait -PassThru
$check.ExitCode
```

退出码 `0` 表示检查通过，`2` 表示该目录已有实例在运行。其他非零值请查看 `.symarm\launcher.log`。

## 构建和检查

需要从源码生成 EXE 时，在仓库根目录执行 `.\launcher\build.cmd`。它会生成两份内容相同的文件，根目录的 `SymArm.exe` 用于本地项目，`output\launcher\SymArm.exe` 可用于分发。准备好项目的 `.venv` 后，可以运行启动器测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s launcher -v
```

图标原稿为 [SymArm.xaml](https://github.com/ganbing-lab/ArmVLA/blob/master/launcher/SymArm.xaml)。构建时会在 `output\icons` 生成 `SymArm.png` 预览和含 16 到 256 像素共十个尺寸的 `SymArm.ico`。图标已嵌入 EXE，分发时无需另带图标文件。
