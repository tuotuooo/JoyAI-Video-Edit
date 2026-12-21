@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   本地实时换装 / 换形象服务
echo ============================================
echo.
echo 正在启动服务，请稍候...
echo 启动后浏览器访问: http://localhost:8080/
echo 关闭服务请按 Ctrl+C 或关闭此窗口
echo.
"C:\Users\asus\miniconda3\python.exe" app.py --port 8080
pause
