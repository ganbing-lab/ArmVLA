@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist "launcher\build.cmd" (
    call "launcher\build.cmd"
    if errorlevel 1 (
        pause
        exit /b 1
    )
    start "" ".\SymArm.exe"
    exit /b
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m collect.ui.workbench
) else (
    uv run python -m collect.ui.workbench
)
if errorlevel 1 pause
