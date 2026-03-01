#!/bin/bash

# stop_milvus.sh - 停止 Milvus 向量数据库服务（Linux 版本）

echo "==============================="
echo "🛑 停止 Milvus 向量数据库服务"
echo "==============================="

# 检查是否安装了 Docker
if ! command -v docker &> /dev/null; then
    echo "❌ 未检测到 Docker，请先安装 Docker"
    echo "📘 安装指南: https://www.docker.com/get-started"
    exit 1
fi

# 检查 Docker 是否正在运行
if ! docker info &> /dev/null; then
    echo "❌ Docker 服务未运行"
    exit 1
fi

echo "🔧 正在停止 Milvus 服务..."

# 停止 Milvus 服务
docker-compose down

if [ $? -eq 0 ]; then
    echo "✅ Milvus 服务停止成功"
    echo "📁 数据已保存到 ./volumes 目录"
else
    echo "❌ Milvus 服务停止失败"
    echo "📘 请检查 Docker 是否正常运行"
fi
