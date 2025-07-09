@echo off
echo Starting Agentic Astrology App...
echo.

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
) else if exist ".venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call .venv\Scripts\activate.bat
) else (
    echo No virtual environment found. Running with system Python...
)

echo.
echo Installing/checking requirements...
pip install -r requirements_simple.txt

echo.
echo Starting the Agentic Astrology App...
python run_app.py

pause 