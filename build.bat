@echo off
setlocal
cd /d "%~dp0"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
if exist "%~dp0..\..\work\cuda\bin\nvcc.exe" if not defined CUDA_PATH set "PATH=%~dp0..\..\work\cuda\bin;%~dp0..\..\work\cuda\bin\x64;%PATH%"
where nvcc >nul 2>nul || (
    echo CUDA compiler missing. Set CUDA_PATH to the CUDA Toolkit directory.
    exit /b 1
)
where cl >nul 2>nul || call :findvs
where cl >nul 2>nul || (
    echo Start this script from an x64 Visual Studio developer prompt.
    exit /b 1
)
nvcc -std=c++17 -O3 -arch=sm_75 -Xcompiler=/MT -cudart=static convolution.cu -o convolution.exe
exit /b %errorlevel%

:findvs
set "locator=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%locator%" exit /b 1
for /f "usebackq tokens=*" %%i in (`"%locator%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vs=%%i"
if defined vs call "%vs%\VC\Auxiliary\Build\vcvars64.bat" >nul
