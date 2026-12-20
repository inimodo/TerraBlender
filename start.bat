@echo off
setlocal EnableExtensions DisableDelayedExpansion

pushd "%~dp0"
if errorlevel 1 (
    echo Could not open the TerraBlender directory.
    pause
    exit /b 1
)
if not exist "pyproject.toml" (
    echo Run start.bat from the complete TerraBlender checkout.
    goto :failed
)

set "TERRA_VENV_PYTHON=%CD%\.venv\Scripts\python.exe"
set "TERRA_PYTHON_PROBE=import sys; supported = sys.implementation.name == 'cpython' and sys.version_info >= (3, 11) and sys.maxsize.bit_length() == 63; print(sys.executable) if supported else sys.exit(1)"
if exist "%TERRA_VENV_PYTHON%" goto :check_environment
if exist ".venv" goto :invalid_environment

call :find_python
if not errorlevel 1 goto :create_environment

echo Installing Python 3.14 through Windows Package Manager...
call :install_package Python.Python.3.14 --scope user
if errorlevel 1 goto :missing_python
call :find_python
if errorlevel 1 goto :missing_python

:create_environment
echo Creating the TerraBlender Python environment...
"%TERRA_BASE_PYTHON%" -m venv ".venv"
if errorlevel 1 goto :invalid_environment

:check_environment
"%TERRA_VENV_PYTHON%" -c "%TERRA_PYTHON_PROBE%" >nul 2>&1
if errorlevel 1 goto :invalid_environment

call :find_blender
if not errorlevel 1 goto :check_dependencies

echo Installing Blender through Windows Package Manager...
call :install_package BlenderFoundation.Blender
if errorlevel 1 goto :missing_blender
call :find_blender
if errorlevel 1 goto :missing_blender

:check_dependencies
rem Skip installation when the current manifest and installed packages still agree.
fc.exe /b "pyproject.toml" ".venv\terrablender-pyproject.toml" >nul 2>&1
if errorlevel 1 goto :install_dependencies
"%TERRA_VENV_PYTHON%" -m pip --disable-pip-version-check check >nul 2>&1
if errorlevel 1 goto :install_dependencies
"%TERRA_VENV_PYTHON%" -c "from importlib.metadata import version; version('terrablender')" >nul 2>&1
if not errorlevel 1 goto :launch

:install_dependencies
echo Installing TerraBlender and its Python dependencies...
"%TERRA_VENV_PYTHON%" -m pip --disable-pip-version-check install --no-input --editable .
if errorlevel 1 goto :failed
"%TERRA_VENV_PYTHON%" -m pip --disable-pip-version-check check
if errorlevel 1 goto :failed
copy /y "pyproject.toml" ".venv\terrablender-pyproject.toml" >nul
if errorlevel 1 goto :failed

:launch
call :create_shortcut
rem Set TERRABLENDER_CONSOLE=1 to keep the console attached for troubleshooting.
if "%TERRABLENDER_CONSOLE%"=="1" goto :launch_console
set "TERRA_VENV_PYTHONW=%CD%\.venv\Scripts\pythonw.exe"
if not exist "%TERRA_VENV_PYTHONW%" goto :launch_console
echo Starting TerraBlender...
start "TerraBlender" "%TERRA_VENV_PYTHONW%" -m terrablender %*
if errorlevel 1 goto :launch_console
popd
exit /b 0

:launch_console
echo Starting TerraBlender...
"%TERRA_VENV_PYTHON%" -m terrablender %*
set "TERRA_EXIT_CODE=%errorlevel%"
if not "%TERRA_EXIT_CODE%"=="0" (
    echo TerraBlender exited with code %TERRA_EXIT_CODE%.
    pause
)
popd
exit /b %TERRA_EXIT_CODE%

:create_shortcut
rem Add a Start menu entry with the TerraBlender icon once. Failures are not fatal.
set "TERRA_SHORTCUT=%APPDATA%\Microsoft\Windows\Start Menu\Programs\TerraBlender.lnk"
if exist "%TERRA_SHORTCUT%" exit /b 0
set "TERRA_ROOT=%CD%"
powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command ^
  "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:TERRA_SHORTCUT);" ^
  "$s.TargetPath = Join-Path $env:TERRA_ROOT '.venv\Scripts\pythonw.exe';" ^
  "$s.Arguments = '-m terrablender';" ^
  "$s.WorkingDirectory = $env:TERRA_ROOT;" ^
  "$s.IconLocation = Join-Path $env:TERRA_ROOT 'src\terrablender\resources\terrablender.ico';" ^
  "$s.Description = 'TerraBlender';" ^
  "$s.Save()" >nul 2>&1
if exist "%TERRA_SHORTCUT%" echo Added TerraBlender to the Start menu.
exit /b 0

:invalid_environment
echo The .venv directory could not be used. Rename it and run start.bat again.
goto :failed

:missing_python
echo Install 64-bit Python 3.11 or later from https://www.python.org/downloads/windows/ and run start.bat again.
goto :failed

:missing_blender
echo Install Blender 4.3 or later from https://www.blender.org/download/ and run start.bat again.
echo For a custom installation, set TERRABLENDER_BLENDER to the full path of blender.exe.
goto :failed

:failed
echo.
pause
popd
exit /b 1

:find_python
set "TERRA_BASE_PYTHON="
for /f "delims=" %%P in ('py.exe -3 -c "%TERRA_PYTHON_PROBE%" 2^>nul') do (
    if exist "%%P" set "TERRA_BASE_PYTHON=%%P"
)
if defined TERRA_BASE_PYTHON exit /b 0
for /f "delims=" %%P in ('python.exe -c "%TERRA_PYTHON_PROBE%" 2^>nul') do (
    if exist "%%P" set "TERRA_BASE_PYTHON=%%P"
)
if defined TERRA_BASE_PYTHON exit /b 0
rem Also check the per-user installer path before the terminal's PATH is refreshed.
set "TERRA_BASE_PYTHON=%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
"%TERRA_BASE_PYTHON%" -c "%TERRA_PYTHON_PROBE%" >nul 2>&1
if not "%errorlevel%"=="0" exit /b 1
exit /b 0

:find_blender
if defined TERRABLENDER_BLENDER (
    set "TERRA_BLENDER_CANDIDATE=%TERRABLENDER_BLENDER%"
    call :check_blender
    if not errorlevel 1 exit /b 0
)
for /f "delims=" %%B in ('where.exe blender.exe 2^>nul') do (
    set "TERRA_BLENDER_CANDIDATE=%%B"
    call :check_blender
    if not errorlevel 1 exit /b 0
)
for /d %%B in ("%ProgramFiles%\Blender Foundation\Blender*") do (
    set "TERRA_BLENDER_CANDIDATE=%%~fB\blender.exe"
    call :check_blender
    if not errorlevel 1 exit /b 0
)
exit /b 1

:check_blender
if not exist "%TERRA_BLENDER_CANDIDATE%" exit /b 1
"%TERRA_VENV_PYTHON%" -c "import re, subprocess, sys; output = subprocess.check_output([sys.argv[1], '--version'], text=True, errors='replace', timeout=15); match = re.search(r'Blender (\d+)\.(\d+)', output); sys.exit(0 if match and tuple(map(int, match.groups())) >= (4, 3) else 1)" "%TERRA_BLENDER_CANDIDATE%" >nul 2>&1
if errorlevel 1 exit /b 1
for %%B in ("%TERRA_BLENDER_CANDIDATE%") do set "TERRABLENDER_BLENDER=%%~fB"
exit /b 0

:install_package
where.exe winget.exe >nul 2>&1
if errorlevel 1 (
    echo Windows Package Manager is unavailable.
    exit /b 1
)
winget.exe install --exact --id "%~1" --source winget --accept-package-agreements --accept-source-agreements --disable-interactivity %2 %3
if not "%errorlevel%"=="0" exit /b 1
exit /b 0
