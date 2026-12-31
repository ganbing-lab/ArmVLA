@echo off
cd /d "%~dp0"
if exist "launcher\build.ps1" (
    powershell.exe -NoProfile -NonInteractive -File "launcher\build.ps1" -IfNeeded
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
