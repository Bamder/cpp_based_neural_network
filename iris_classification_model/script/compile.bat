@echo off
powershell -Command "Write-Host 'Script[compile.bat]: 开始编译 Iris Classification Model' -ForegroundColor Green"
echo.

REM 切换到项目根目录（回到script目录的上一级）
cd /d %~dp0\..

if not exist build (
    mkdir build
)
cd build

REM 生成 CMake 配置
cmake ..

REM 编译文件
cmake --build . --config Debug

pause