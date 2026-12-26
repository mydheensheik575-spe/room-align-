@echo off
title RoomAlign AI
echo ========================================================
echo Starting RoomAlign AI - Spatial Layout Optimization...
echo ========================================================
"%~dp0pyenv\python.exe" -m streamlit run "%~dp0app.py"
pause
