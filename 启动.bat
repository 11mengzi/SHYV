@echo off
rem ============================================================
rem  SHYV 0.2B local chat - one click launcher (Windows)
rem  Keep this file next to app\ and model\
rem ============================================================
chcp 65001 >nul 2>nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   SHYV 0.2B  local chat
echo ============================================================
echo.

rem ---------- 1. locate python ----------
set "PY="
py -3 -c "import sys" >nul 2>nul && set "PY=py -3"
if not defined PY (
  python -c "import sys" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [ERROR] Python not found.
  echo   Install Python 3.10+ from https://www.python.org/downloads/
  echo   During install tick "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)
for /f "delims=" %%v in ('%PY% -c "import sys;print(sys.version.split()[0])"') do set "PYVER=%%v"
echo [1/4] Python %PYVER% found.

rem ---------- 2. check model files ----------
if not exist "model\model.safetensors" goto :nomodel
if not exist "model\tokenizer.json" goto :nomodel
if not exist "model\config.json" goto :nomodel
echo [2/4] Model files OK.

rem ---------- 3. venv + deps (first run only) ----------
if not exist ".venv\Scripts\python.exe" (
  echo [3/4] First run: creating environment, 3-8 minutes...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create venv.
    pause
    exit /b 1
  )
  .venv\Scripts\python.exe -m pip install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/
  echo    installing torch ^(CPU build, about 200 MB^)...
  .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 (
    echo    fallback to Tsinghua mirror...
    .venv\Scripts\python.exe -m pip install torch -i https://mirrors.aliyun.com/pypi/simple/
  )
  echo    installing transformers / tokenizers / safetensors...
  .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
  if errorlevel 1 (
    echo [ERROR] Dependency install failed. Check network and rerun.
    pause
    exit /b 1
  )
) else (
  echo [3/4] Environment ready.
)

rem ---------- 4. run ----------
echo [4/4] Starting chat. Type "exit" to quit.
echo.
.venv\Scripts\python.exe app\chat_simple.py --model-dir model --dtype auto %*
echo.
echo Chat ended.
pause
exit /b 0

:nomodel
echo [2/4] Model files MISSING.
echo.
echo   Put these three files into the "model" folder:
echo     model.safetensors
echo     config.json
echo     tokenizer.json
echo.
pause
exit /b 1
