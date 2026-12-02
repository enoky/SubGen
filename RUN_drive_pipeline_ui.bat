@echo off
rem SubGen Drive pipeline web UI. Opens http://127.0.0.1:8080 in your browser.
rem Close this window (or press Ctrl+C) to stop it.
cd /d "%~dp0"
call uv run python drive_pipeline_ui.py %*
pause
