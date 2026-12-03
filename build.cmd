@echo off
rem Build the pyhygrothermfem wheel for this machine's Python and install it in .venv.
rem   build.cmd          wheel into dist\ and install it
rem   build.cmd setup    create .venv first (newest build tools, eager upgrade)
setlocal
set "ROOT=%~dp0"
set "VENV=%ROOT%.venv"

if /i "%~1"=="setup" (
    py -3 -m venv "%VENV%" || exit /b 1
    "%VENV%\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
    "%VENV%\Scripts\python.exe" -m pip install --upgrade --upgrade-strategy eager ^
        scikit-build-core pybind11 cmake ninja numpy scipy pytest build || exit /b 1
)

rem MSVC environment for the Ninja generator. vswhere's path holds "(x86)", whose
rem parenthesis would end the for clause, so it goes through delayed expansion.
setlocal EnableDelayedExpansion
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
for /f "usebackq delims=" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo No Visual Studio C++ toolset found.
    exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

set "PATH=%VENV%\Scripts;%PATH%"
set "CMAKE_GENERATOR=Ninja"
"%VENV%\Scripts\python.exe" -m pip wheel "%ROOT%." --no-build-isolation --no-deps -w "%ROOT%dist" || exit /b 2
for %%w in ("%ROOT%dist\pyhygrothermfem-*.whl") do set "WHEEL=%%w"
"%VENV%\Scripts\python.exe" -m pip install --force-reinstall --no-deps "%WHEEL%" || exit /b 3
echo Built and installed %WHEEL%
