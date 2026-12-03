@echo off
rem Start the classifier UI on Windows:  scripts\start_ui.bat   then open http://localhost:8050
cd /d "%~dp0\.."
if not exist logs mkdir logs
python scripts\ui.py --port 8050
