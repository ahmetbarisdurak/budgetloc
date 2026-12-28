@echo off
rem Create the Python environment next to the code. Run once after unpacking (Windows).
cd /d "%~dp0"
where uv >nul 2>nul
if %errorlevel%==0 (
  uv venv --python 3.12 .venv || exit /b 1
  uv pip install --python .venv\Scripts\python.exe -r requirements.txt || exit /b 1
) else (
  py -3.12 -m venv .venv 2>nul || python -m venv .venv || exit /b 1
  .venv\Scripts\python.exe -m pip install -r requirements.txt || exit /b 1
)
.venv\Scripts\python.exe --version
echo environment ready
