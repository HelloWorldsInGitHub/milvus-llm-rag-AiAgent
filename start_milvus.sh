#!/bin/bash

# start_milvus.sh - 启动 Milvus 向量数据库服务（Linux 版本）

echo "==============================="
echo "🚀 启动 Milvus 向量数据库服务"
echo "==============================="

# 检查是否安装了 Docker
if ! command -v docker &> /dev/null; then
    echo "❌ 未检测到 Docker，请先安装 Docker"
    echo "📘 安装指南: https://www.docker.com/get-started"
    exit 1
fi

# 检查 Docker 是否正在运行
if ! docker info &> /dev/null; then
    echo "❌ Docker 服务未运行，请先启动 Docker"
    echo "💡 提示: sudo systemctl start docker"
    exit 1
fi

# 创建必要的目录
mkdir -p ./volumes/etcd
mkdir -p ./volumes/minio
mkdir -p ./volumes/milvus

echo "📁 创建了必要的目录结构"
echo "🔧 正在启动 Milvus 服务..."

# 启动 Milvus 服务
docker-compose up -d

if [ $? -eq 0 ]; then
    echo "✅ Milvus 服务启动成功"
    echo "📍 服务地址: localhost:19530"
    echo "📊 管理界面: http://localhost:9091"
    echo "ℹ️  服务正在启动中，可能需要几秒钟时间完全就绪"
    echo ""
    echo "📝 查看服务状态: docker-compose ps"
    echo "🛑 停止服务: docker-compose down"
else
    echo "❌ Milvus 服务启动失败"
    echo "📘 请检查 Docker 是否正常运行，以及端口是否被占用"
fi
