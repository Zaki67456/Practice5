@echo off
echo Starting MNIST FastAPI backend on http://127.0.0.1:8000 ...
cd /d "%~dp0backend"
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
pause
