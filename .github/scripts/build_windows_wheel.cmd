@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Select the validated stable, x64 toolset in this process only.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" exit /b 1
set "VS_ROOT="
for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64 -property installationPath`) do set "VS_ROOT=%%I"
if not defined VS_ROOT exit /b 1
if not exist "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" exit /b 1
call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44
if errorlevel 1 exit /b 1
if not "%VCToolsVersion:~0,6%"=="14.44." exit /b 1
if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" exit /b 1
set "OPENLBM_WINDOWS_REPAIR_PROOF=%CD%\windows-repair-proof.json"
if exist "%OPENLBM_WINDOWS_REPAIR_PROOF%" exit /b 1
set "CMAKE_GENERATOR=Ninja"
set "CC=cl"
set "CXX=cl"
rem Record actual /MT compile/link commands in hosted CI (CIBW stdout).
set "SKBUILD_BUILD_VERBOSE=true"
set "CIBW_BUILD_VERBOSITY=1"
python -m pip install --only-binary=:all: cibuildwheel==2.23.3
if errorlevel 1 exit /b 1
python -m cibuildwheel --output-dir wheelhouse
if errorlevel 1 exit /b 1
if not exist "%OPENLBM_WINDOWS_REPAIR_PROOF%" exit /b 1
endlocal
