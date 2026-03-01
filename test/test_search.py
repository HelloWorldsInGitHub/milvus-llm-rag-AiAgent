# 测试Milvus检索函数

from agent.rag.vector_store_milvus import VectorStoreMilvus


def test_search_function():
    """测试检索函数"""
    print("=== 测试Milvus检索函数 ===")
    
    try:
        # 初始化vector_store
        vector_store = VectorStoreMilvus(
            host="192.168.1.50",
            port="19530",
            collection_name="ai_agent_knowledge"
        )
        print("✅ 初始化VectorStore成功")
        
        # 测试基本检索
        print("\n=== 测试1: 基本检索 ===")
        query = "什么是Qwen2？"
        results = vector_store.search(query)
        print(f"查询: {query}")
        print(f"结果数量: {len(results)}")
        for i, result in enumerate(results):
            print(f"结果{i+1}: {result}")
        
        # 测试带分数的检索
        print("\n=== 测试2: 带分数的检索 ===")
        results_with_scores = vector_store.search(query, return_scores=True)
        print(f"查询: {query}")
        print(f"结果数量: {len(results_with_scores)}")
        for i, result in enumerate(results_with_scores):
            print(f"结果{i+1}: 相似度={result['score']:.4f} - {result['text']}")
        
        # 测试不同查询
        print("\n=== 测试3: 不同查询 ===")
        queries = [
            "什么是Milvus？",
            "什么是RAG？",
            "什么是Token？"
        ]
        
        for q in queries:
            results = vector_store.search(q, top_k=2)
            print(f"\n查询: {q}")
            print(f"结果数量: {len(results)}")
            for i, result in enumerate(results):
                print(f"结果{i+1}: {result}")
        
        # 测试优化参数
        print("\n=== 测试4: 优化参数 ===")
        results_optimized = vector_store.search(
            "什么是Qwen2？",
            top_k=5,
            metric_type="L2",
            nprobe=30
        )
        print(f"查询: 什么是Qwen2？")
        print(f"优化参数结果数量: {len(results_optimized)}")
        for i, result in enumerate(results_optimized):
            print(f"结果{i+1}: {result}")
        
        print("\n✅ 所有检索测试完成")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")


if __name__ == "__main__":
    test_search_function()
