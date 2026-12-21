@echo off
chcp 65001 >nul
setlocal
set HTTP_PROXY=
set HTTPS_PROXY=
set http_proxy=
set https_proxy=
"C:\cuiarm\ComfyUI_windows_portable\python_embeded\python.exe" "%~dp0run_joyai.py"
pause
