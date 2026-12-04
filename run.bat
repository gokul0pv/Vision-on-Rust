@echo off
rem Vision on Rust: the window. Builds first if the exe is missing.
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\mingw-binutils\bin;%PATH%"
if not exist target\release\vforge.exe (
  cargo build --release || goto :fail
)
rem the WebView2 loader must sit beside the exe (other PCs have none on PATH)
if not exist target\release\WebView2Loader.dll (
  for /r target\release\build %%f in (x64\WebView2Loader.dll) do if exist "%%f" copy /y "%%f" target\release\ >nul
)
start "" target\release\vforge.exe ui
exit /b 0
:fail
echo Build failed.
pause
exit /b 1
