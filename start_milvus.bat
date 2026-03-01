@echo off

echo ================================
echo 🚀 启动 Milvus 向量数据库服务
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
    echo ❌ Docker 服务未运行，请先启动 Docker
    pause
    exit /b 1
)

REM 创建必要的目录
mkdir .\volumes\etcd 2>nul
mkdir .\volumes\minio 2>nul
mkdir .\volumes\milvus 2>nul

echo 📁 创建了必要的目录结构
echo 🔧 正在启动 Milvus 服务...

REM 启动 Milvus 服务
docker-compose up -d

if %errorlevel% equ 0 (
    echo ✅ Milvus 服务启动成功
    echo 📍 服务地址: localhost:19530
    echo 📊 管理界面: http://localhost:9091
    echo ℹ️  服务正在启动中，可能需要几秒钟时间完全就绪
    echo 
    echo 📝 查看服务状态: docker-compose ps
    echo 🛑 停止服务: docker-compose down
) else (
    echo ❌ Milvus 服务启动失败
    echo 📘 请检查 Docker 是否正常运行，以及端口是否被占用
)

pause
