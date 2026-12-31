@echo off
cd /d "%~dp0"
uv run --locked --extra upload python -m collect.ui.upload
if errorlevel 1 pause
