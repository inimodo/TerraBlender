@echo off
setlocal EnableExtensions
rem Installs the optional AI packages (facades, asset placement, 3D assets) into TerraBlender's environment.
rem Uses PyTorch with CUDA when an NVIDIA driver is present, else the CPU build.

pushd "%~dp0\.."
set "TERRA_VENV_PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%TERRA_VENV_PYTHON%" (
    echo Run start.bat once first, so that the TerraBlender environment exists.
    goto :failed
)
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA driver found: installing the CPU build of PyTorch.
    set "TERRA_TORCH_INDEX=https://download.pytorch.org/whl/cpu"
) else (
    echo NVIDIA driver found: installing PyTorch with CUDA.
    set "TERRA_TORCH_INDEX=https://download.pytorch.org/whl/cu128"
)
"%TERRA_VENV_PYTHON%" -m pip install --upgrade torch --index-url "%TERRA_TORCH_INDEX%"
if errorlevel 1 goto :failed
"%TERRA_VENV_PYTHON%" -m pip install -e ".[ai]"
if errorlevel 1 goto :failed
"%TERRA_VENV_PYTHON%" -c "import torch; print('PyTorch', torch.__version__, '- CUDA devices:', torch.cuda.device_count())"
echo The AI packages are installed. Models download into each project on first use.
popd
pause
exit /b 0

:failed
echo Installing the AI packages failed.
popd
pause
exit /b 1
