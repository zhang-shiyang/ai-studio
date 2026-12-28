@echo off
cd /d "%~dp0"
echo ================================================
echo   AI 极简创作台 (Black-Box ComfyUI Studio)
echo   访问地址: http://127.0.0.1:8098
echo ================================================
start "" http://127.0.0.1:8098
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8098
pause
