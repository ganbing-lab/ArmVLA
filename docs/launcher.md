# SymArm Windows 启动器

## 双击运行

把单个 `SymArm.exe` 放到桌面或其他可访问的位置，双击即可打开现有的 SymArm 工作台。支持 Windows 10/11 x64 和 .NET Framework 4.8。首次启动需要连接 GitHub 和 PyPI，无需管理员权限、Git、预装 Python 或 uv。等待进度条走完即可，不必另开命令窗口。

启动器在当前用户的 `%LOCALAPPDATA%\SymArm` 目录安装程序。在资源管理器地址栏粘贴这个路径即可查看。

| 内容 | 相对安装目录的位置 |
| --- | --- |
| 工作台与硬件配置 | `app\collect\config.yaml` |
| 默认录制目录 | `app\dataset\raw` |
| 标注、报告和虚拟录制 | `app\output` |
| 启动和安装日志 | `launcher.log` |

这是独立安装。使用原有的录制时，在工作台「数据集」页浏览原 RAW 目录。要把新录制也保存到原目录，可在上述配置里把 `recording.output_dir` 设成原目录的绝对路径。接入设备前核对串口、舵机标定和相机配置。仅打开工作台不会连接硬件。

## 安装和更新范围

- 启动器从 uv 官方发布页获取固定版本，核对压缩包和 `uv.exe` 的 SHA-256。Python、缓存和依赖均保存在当前用户的安装目录内。启动器只为子进程设置环境变量。
- 工作台用项目指定的 Python 版本（当前为 3.11）和 `uv.lock` 安装采集及上传依赖。数据集 WebUI 使用独立的 Python 3.13.9 环境。查看器下载失败时仍可使用工作台，下次联网启动会重试。
- [转换环境](training.md)保留在 `app\train\.venv`，需要时可在 WebUI 确认安装。外部仿真程序、模型权重和设备驱动不随启动器安装。
- 每次打开都查询 [ArmVLA 的 master](https://github.com/ganbing-lab/ArmVLA/tree/master)。有新提交时按提交号下载，核对压缩包中的版本，更新程序文件并按需重建环境。工作台运行期间不切换版本。只有推送到 GitHub 的提交才会分发给用户，请确保信任该仓库。这个过程不替换桌面的 EXE。
- 更新保留已有的 `collect/config.yaml`、`dataset`、`output` 和独立转换环境。其他由启动器管理的代码和虚拟环境可能被替换。更新后会实际检查工作台窗口，失败时回滚。切换中断后，再次打开会先恢复。
- 已完整安装的工作台在检查更新失败时可继续打开。首次安装失败时，点击「查看日志」检查失败步骤，排除网络或磁盘问题后点击「修复重试」。

## 维护和检查

从仓库根目录打开 PowerShell，使用 Windows 自带的 C# 编译器构建。构建时把更新程序嵌入 EXE。分发时只需提供 `output\launcher\SymArm.exe`。构建产物不提交到 Git。

```powershell
.\launcher\build.ps1
uv run --no-sync python -m unittest discover -s launcher -v
```

下列参数可按需使用。常规启动无需参数。

| 参数 | 效果 |
| --- | --- |
| `--offline` | 跳过联网检查，直接使用已安装的工作台 |
| `--repair` | 联网重新准备程序和两个受管环境，保留用户配置和数据 |
| `--check` | 执行安装或更新并检查工作台和查看器，然后退出。可与上述任一参数组合 |

例如，以下命令验证已安装版本能否离线运行。退出码 0 表示检查通过，2 表示已有启动器或工作台在运行，其他非零值请查看日志。

```powershell
$check = Start-Process .\output\launcher\SymArm.exe -ArgumentList '--check','--offline' -Wait -PassThru
$check.ExitCode
```

移动或删除 EXE 不影响已有数据。若要移除安装目录，先关闭工作台并另行备份配置、录制、标注和导出结果。
