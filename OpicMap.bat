@echo off
rem Starts OpicMap. This command window closes by itself as soon as the app starts.
rem The desktop icon (made by "Install OpicMap.bat") starts the app without any command window.
setlocal
cd /d "%~dp0"
call :find_python
if not defined PY goto no_python
%PY% run_app.py --detached
if errorlevel 1 pause
exit /b 0

:no_python
echo Python was not found.
echo Open the Anaconda Prompt (or any command window in which "python" works),
echo go to this folder and type:    python run_app.py
pause
exit /b 1

:find_python
rem Sets PY to a command that starts Python: the one on the search path,
rem else Anaconda or Miniconda in their usual folders, else the py launcher.
set "PY="
python -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY exit /b 0
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do call :try_conda "%%~D"
if defined PY exit /b 0
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
exit /b 0

:try_conda
if defined PY exit /b 0
if not exist "%~1\Scripts\activate.bat" exit /b 0
call "%~1\Scripts\activate.bat" "%~1"
set "PY=python"
exit /b 0
