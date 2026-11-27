@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting H3 Drama Studio (http://127.0.0.1:7868) ...
start "" python -u web_app.py
timeout /t 2 >nul
start "" "http://127.0.0.1:7868"
