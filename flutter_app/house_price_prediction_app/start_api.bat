@echo off
rem Keep this file in the same folder as api.py.
rem Your free ngrok domain (no https://).
set NGROK_DOMAIN=straw-onlooker-zoologist.ngrok-free.dev

cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"

start "House Price API" cmd /k python -m uvicorn api:app --port 8000
start "ngrok tunnel" cmd /k ngrok http --url=%NGROK_DOMAIN% 8000