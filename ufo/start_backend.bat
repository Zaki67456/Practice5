@echo off
echo Starting UFO FastAPI backend on http://127.0.0.1:8001 ...
cd /d "%~dp0backend"
uvicorn main:app --host 127.0.0.1 --port 8001 --reload
pause
