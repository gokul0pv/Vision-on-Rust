@echo off
rem Vision on Rust: release build (Vulkan + CUDA backends, kernel/autotune disk cache).
rem Needs: Rust GNU toolchain, MSYS2 binutils in %LOCALAPPDATA%\mingw-binutils,
rem and GCC (winlibs, msvcrt build) in %LOCALAPPDATA%\mingw-gcc for the
rem disk cache's C code (turso/aegis). GCC goes LAST on PATH: Rust still links
rem with its own toolchain where it can.
setlocal
cd /d "%~dp0"
set "G=%LOCALAPPDATA%\mingw-gcc\mingw64\bin"
set "PATH=%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\mingw-binutils\bin;%PATH%;%G%"
set "CC_x86_64_pc_windows_gnu=%G%\gcc.exe"
set "AR_x86_64_pc_windows_gnu=%G%\ar.exe"
cargo build --release %* || exit /b 1
rem the WebView2 loader must sit beside the exe (other PCs have none on PATH)
if not exist target\release\WebView2Loader.dll (
  for /r target\release\build %%f in (x64\WebView2Loader.dll) do if exist "%%f" copy /y "%%f" target\release\ >nul
)
exit /b 0
