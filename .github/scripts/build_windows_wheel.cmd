@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Discover an x64 MSVC v14x toolset (or honor OPENLBM_MSVC_TOOLSET=14.<minor>) in this process only.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    >&2 echo ERROR: Visual Studio Installer vswhere.exe not found at "%VSWHERE%".
    exit /b 1
)
set "VS_ROOT="
for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_ROOT=%%I"
if not defined VS_ROOT (
    >&2 echo ERROR: No Visual Studio installation with Microsoft.VisualStudio.Component.VC.Tools.x86.x64 was found.
    exit /b 1
)
if not exist "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" (
    >&2 echo ERROR: vcvars64.bat not found under "%VS_ROOT%\VC\Auxiliary\Build".
    exit /b 1
)
if defined OPENLBM_MSVC_TOOLSET (
    echo "%OPENLBM_MSVC_TOOLSET%"| findstr /r "^\"14\.[0-9][0-9]*\"$" >nul
    if errorlevel 1 (
        >&2 echo ERROR: OPENLBM_MSVC_TOOLSET must use format "14.<minor>", got "%OPENLBM_MSVC_TOOLSET%".
        exit /b 1
    )
    call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=%OPENLBM_MSVC_TOOLSET%
) else (
    call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat"
)
if errorlevel 1 (
    >&2 echo ERROR: vcvars64.bat failed to initialize the x64 MSVC developer environment.
    exit /b 1
)
if not defined VCToolsVersion (
    >&2 echo ERROR: vcvars64.bat did not set VCToolsVersion.
    exit /b 1
)
echo "%VCToolsVersion%"| findstr /r "^\"14\.[0-9][0-9]*\.[0-9][0-9]*\"$" >nul
if errorlevel 1 (
    >&2 echo ERROR: Expected MSVC v14x VCToolsVersion in format "14.<minor>.<patch>", got "%VCToolsVersion%".
    exit /b 1
)
if defined OPENLBM_MSVC_TOOLSET (
    echo "%VCToolsVersion%"| findstr /b /l /c:"\"%OPENLBM_MSVC_TOOLSET%." >nul
    if errorlevel 1 (
        >&2 echo ERROR: Requested OPENLBM_MSVC_TOOLSET="%OPENLBM_MSVC_TOOLSET%", but vcvars64.bat activated VCToolsVersion="%VCToolsVersion%".
        exit /b 1
    )
)
if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" (
    >&2 echo ERROR: Expected x64 target architecture, got VSCMD_ARG_TGT_ARCH="%VSCMD_ARG_TGT_ARCH%".
    exit /b 1
)
set "OPENLBM_WINDOWS_REPAIR_PROOF=%CD%\windows-repair-proof.json"
if exist "%OPENLBM_WINDOWS_REPAIR_PROOF%" (
    >&2 echo ERROR: Refusing to overwrite existing repair proof file "%OPENLBM_WINDOWS_REPAIR_PROOF%".
    exit /b 1
)
set "CMAKE_GENERATOR=Ninja"
set "CC=cl"
set "CXX=cl"
rem Record actual /MT compile/link commands in hosted CI (CIBW stdout).
set "SKBUILD_BUILD_VERBOSE=true"
set "CIBW_BUILD_VERBOSITY=1"
python -m pip install --only-binary=:all: cibuildwheel==2.23.3
if errorlevel 1 (
    >&2 echo ERROR: Failed to install cibuildwheel==2.23.3 via pip.
    exit /b 1
)
python -m cibuildwheel --output-dir wheelhouse
if errorlevel 1 (
    >&2 echo ERROR: cibuildwheel failed while building or repairing the Windows wheel.
    exit /b 1
)
if not exist "%OPENLBM_WINDOWS_REPAIR_PROOF%" (
    >&2 echo ERROR: Expected Windows repair proof file was not created at "%OPENLBM_WINDOWS_REPAIR_PROOF%".
    exit /b 1
)
endlocal
