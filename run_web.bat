@echo off
title RoomAlign AI Web Launcher
echo Starting RoomAlign AI FastAPI Backend (port 8000) and HTML/JS Frontend (port 5500)...
start "RoomAlign Backend (FastAPI)" "%~dp0pyenv\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
timeout /t 2 /nobreak >nul
start "RoomAlign Frontend (HTTP)" "%~dp0pyenv\python.exe" -m http.server 5500 --directory "%~dp0frontend"
timeout /t 1 /nobreak >nul
start http://localhost:5500
echo Both servers started. Close those terminal windows to stop them.
