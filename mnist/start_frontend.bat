@echo off
echo Starting MNIST Streamlit frontend on http://localhost:8501 ...
cd /d "%~dp0frontend"
streamlit run app.py --server.port 8501
pause
