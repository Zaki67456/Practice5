@echo off
echo Starting UFO Streamlit frontend on http://localhost:8502 ...
cd /d "%~dp0frontend"
streamlit run app.py --server.port 8502
pause
