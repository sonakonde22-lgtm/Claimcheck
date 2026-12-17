@echo off
REM Windows: install everything and run the project once.   Usage: setup_and_run.bat
cd /d "%~dp0"
if not exist .venv ( py -3 -m venv .venv || python -m venv .venv )
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt || goto :error
python run_pipeline.py || goto :error
python -m pytest -q || goto :error
echo.
echo Done. Start the app:  .venv\Scripts\activate ^&^& streamlit run app.py
pause
exit /b 0
:error
echo Something failed - see the message above.
pause
exit /b 1
