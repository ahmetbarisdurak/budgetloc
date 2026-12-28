@echo off
rem Start the interactive demo on http://localhost:8765 with the bundled example issues (Windows).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe call setup.bat
if not exist .venv\Scripts\python.exe exit /b 1
rem read and print text as UTF-8, whatever the Windows code page is
set PYTHONUTF8=1
rem the tokenizer file shipped with the demo, so nothing has to be downloaded for it
if exist data\cache\tiktoken set "TIKTOKEN_CACHE_DIR=%~dp0data\cache\tiktoken"
rem if the embedding model is already on this machine, do not contact the model hub at all
if exist "%USERPROFILE%\.cache\huggingface\hub\models--Alibaba-NLP--gte-modernbert-base" set HF_HUB_OFFLINE=1
.venv\Scripts\python.exe app\server.py --demo --open %*
