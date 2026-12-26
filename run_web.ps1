$Root = $PSScriptRoot
$Py = Join-Path $Root "pyenv\python.exe"

Write-Host "Starting RoomAlign AI FastAPI Backend on http://localhost:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath $Py -ArgumentList "-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","8000","--reload" -WorkingDirectory $Root

Start-Sleep -Seconds 2
Write-Host "Starting RoomAlign AI Frontend on http://localhost:5500 ..." -ForegroundColor Green
Start-Process -FilePath $Py -ArgumentList "-m","http.server","5500","--directory","frontend" -WorkingDirectory $Root

Start-Sleep -Seconds 1
Start-Process "http://localhost:5500"
Write-Host "Ready! Close the two server windows when done." -ForegroundColor Yellow
