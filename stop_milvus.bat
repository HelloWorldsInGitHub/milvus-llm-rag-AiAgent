@echo off

echo ================================
echo 🛑 停止 Milvus 向量数据库服务
echo ================================

REM 检查是否安装了 Docker
docker --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ 未检测到 Docker，请先安装 Docker
    echo 📘 安装指南: https://www.docker.com/get-started
    pause
    exit /b 1
)

REM 检查 Docker 是否正在运行
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Docker 服务未运行
    pause
    exit /b 1
)

echo 🔧 正在停止 Milvus 服务...

REM 停止 Milvus 服务
docker-compose down

if %errorlevel% equ 0 (
    echo ✅ Milvus 服务停止成功
    echo 📁 数据已保存到 .\volumes 目录
) else (
    echo ❌ Milvus 服务停止失败
    echo 📘 请检查 Docker 是否正常运行
)

pause
