#!/usr/bin/env python3
# test_all_modules.py - 测试所有模块功能

import os
import sys
from agent.rag.local_rag import LocalRAG

# 添加项目根目录到 Python 路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import transformers
print(f"Transformers版本: {transformers.__version__}")
def test_faiss_store():
    """测试 FAISS 向量存储功能"""
    print("=" * 70)
    print("🧪 测试 FAISS 向量存储功能")
    print("=" * 70)
    
    try:
        # 初始化 LocalRAG 并使用 FAISS 存储
        print("\n1. 初始化 LocalRAG (使用 FAISS 存储)...")
        rag = LocalRAG(
            docs_path="../data/docs",  # 使用现有的示例文档
            vector_store="faiss"
        )
        print("✅ LocalRAG 初始化成功")
        
        # 测试查询
        print("\n2. 测试知识库查询...")
        test_query = "公司的产品是什么？"
        print(f"   📝 查询: {test_query}")
        results = rag.query(test_query, top_k=2)
        print(f"   ✅ 找到 {len(results)} 条结果")
        for i, result in enumerate(results, 1):
            print(f"   📄 结果 {i}: {result[:100]}...")
        
        print("\n✅ FAISS 向量存储测试通过")
        return True
        
    except Exception as e:
        print(f"\n❌ FAISS 测试失败: {e}")
        return False

def test_milvus_store():
    """测试 Milvus 向量存储功能"""
    print("\n" + "=" * 70)
    print("🧪 测试 Milvus 向量存储功能")
    print("=" * 70)
    
    try:
        # 初始化 LocalRAG 并使用 Milvus 存储
        print("\n1. 初始化 LocalRAG (使用 Milvus 存储)...")
        rag = LocalRAG(
            docs_path="../data/docs",  # 使用现有的示例文档
            vector_store="milvus",
            milvus_host="localhost",
            milvus_port="19530",
            milvus_collection="test_ai_agent"
        )
        print("✅ LocalRAG 初始化成功")
        
        # 构建索引
        print("\n2. 构建知识库索引...")
        rag.build_index()
        print("✅ 索引构建成功")
        
        # 测试查询
        print("\n3. 测试知识库查询...")
        test_query = "公司的产品是什么？"
        print(f"   📝 查询: {test_query}")
        results = rag.query(test_query, top_k=2)
        print(f"   ✅ 找到 {len(results)} 条结果")
        for i, result in enumerate(results, 1):
            print(f"   📄 结果 {i}: {result[:100]}...")
        
        print("\n✅ Milvus 向量存储测试通过")
        return True
        
    except Exception as e:
        print(f"\n❌ Milvus 测试失败: {e}")
        print("\n⚠️ 注意: Milvus 测试失败可能是因为 Milvus 服务未启动")
        print("💡 请先运行 start_milvus.bat (Windows) 或 start_milvus.sh (Linux) 启动 Milvus 服务")
        return False

def main():
    """主测试函数"""
    print("🚀 启动所有模块测试...")
    print("\n📋 测试计划:")
    print("1. 测试 FAISS 向量存储")
    print("2. 测试 Milvus 向量存储")
    print("3. 汇总测试结果")
    
    # 运行测试
    print("\n" + "-" * 70)
    faiss_result = test_faiss_store()
    
    print("\n" + "-" * 70)
    milvus_result = test_milvus_store()
    
    # 汇总结果
    print("\n" + "=" * 70)
    print("📊 测试结果汇总")
    print("=" * 70)
    print(f"✅ FAISS 向量存储: {'通过' if faiss_result else '失败'}")
    print(f"✅ Milvus 向量存储: {'通过' if milvus_result else '失败'}")
    
    # 计算总体结果
    if faiss_result and milvus_result:
        print("\n🎉 所有测试通过！所有模块功能正常")
        return 0
    elif faiss_result:
        print("\n⚠️ 部分测试通过: FAISS 存储正常，Milvus 存储需要检查")
        print("💡 请确保 Milvus 服务已启动并运行在正确的地址和端口")
        return 1
    else:
        print("\n❌ 测试失败: FAISS 存储出现问题")
        return 2

if __name__ == "__main__":
    sys.exit(main())
