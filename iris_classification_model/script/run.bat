@echo off
powershell -Command "Write-Host 'Script[run.bat]: 开始运行 Iris Classification Model' -ForegroundColor Green"
echo.

REM 切换到项目根目录（回到script目录的上一级）
cd /d %~dp0\..

REM 运行可执行文件
.\build\Debug\iris_classification.exe

pause