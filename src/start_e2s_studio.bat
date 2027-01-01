@echo off
setlocal
if exist "%~dp0e2s_studio.exe" (
    cd /d "%~dp0"
    e2s_studio.exe
) else if exist "%~dp0..\release\e2s_studio.exe" (
    cd /d "%~dp0..\release"
    e2s_studio.exe
) else (
    cd /d "%~dp0e2s_studio"
    cargo run --release
)
