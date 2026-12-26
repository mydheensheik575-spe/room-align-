Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "Starting RoomAlign AI - Spatial Layout Optimization..." -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Cyan
& "$PSScriptRoot\pyenv\python.exe" -m streamlit run "$PSScriptRoot\app.py"
