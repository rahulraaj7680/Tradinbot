# Startup Script for XAUUSD Trading Bot

Write-Host "Starting XAUUSD Trading Bot..." -ForegroundColor Cyan

# 1. Start Backend in a new window
Write-Host "Launching Backend (Port 5000)..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "python backend/app.py"

# 2. Start Frontend in a new window
Write-Host "Launching Frontend (Port 5173)..."
Set-Location frontend
Start-Process powershell -ArgumentList "-NoExit", "-Command", "npm run dev"

Write-Host "`nReady! Please wait a few seconds and then visit: http://localhost:5173" -ForegroundColor Green
