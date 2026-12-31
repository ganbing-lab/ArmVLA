@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m collect.ui.workbench
) else (
    uv run python -m collect.ui.workbench
)
if errorlevel 1 pause
