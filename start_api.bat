@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
start "House Price API" cmd /k python -m uvicorn api:app --port 8000
start "ngrok tunnel" cmd /k ngrok http --url=straw-onlooker-zoologist.ngrok-free.dev 8000
