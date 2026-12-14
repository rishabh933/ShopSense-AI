@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\ready.txt" goto run
echo First-time setup requires internet and Python 3.12.
py -3.12 -m venv .venv || goto fallback
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fallback
echo installed > ".venv\ready.txt"
:run
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --browser.serverAddress localhost --browser.gatherUsageStats false
if errorlevel 1 goto fallback
exit /b
:fallback
echo Streamlit could not start. Opening the full offline dashboard.
start "" "%~dp0ShopSense.html"
pause
