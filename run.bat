@echo off
setlocal
cd /d "%~dp0"
if not exist convolution.exe call build.bat
if not exist convolution.exe goto failure
convolution.exe test || goto failure
convolution.exe run || goto failure
echo.
echo Open output.txt to see the filtered matrix.
pause
exit /b 0

:failure
echo.
echo Run failed. See README.md for requirements and input formats.
pause
exit /b 1
