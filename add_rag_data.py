# 添加RAG测试数据到Milvus

from agent.rag.vector_store_milvus import VectorStoreMilvus


def add_rag_test_data():
    """添加RAG测试数据到Milvus"""
    print("=== 添加RAG测试数据 ===")
    
    try:
        # 连接到Milvus
        vector_store = VectorStoreMilvus(
            host="192.168.1.50",
            port="19530",
            collection_name="ai_agent_knowledge"
        )
        print("✅ Milvus连接成功")
        
        # 准备测试数据
        test_data = [
            # 关于Qwen2模型的信息
            "Qwen2是阿里云推出的新一代大语言模型，具有强大的语言理解和生成能力",
            "Qwen2-1.5B-Instruct是Qwen2系列中的轻量级模型，适合在本地部署",
            "Qwen2模型支持多种自然语言处理任务，包括问答、摘要、翻译等",
            "Qwen2模型采用了先进的Transformer架构，具有优秀的性能表现",
            "Qwen2模型在多个基准测试中取得了优异的成绩",
            
            # 关于Milvus的信息
            "Milvus是一个高性能向量数据库，专为AI应用设计",
            "Milvus支持高效的相似度搜索，适合RAG系统的知识检索",
            "Milvus可以存储和检索大规模的向量数据，支持 billions级别的向量",
            "Milvus提供了丰富的API接口，支持多种编程语言",
            "Milvus采用了分布式架构，可以水平扩展",
            
            # 关于RAG的信息
            "RAG是检索增强生成的缩写，用于提高大模型回答的准确性",
            "RAG系统结合了向量数据库和大语言模型的优势",
            "RAG的核心流程包括：问题分析、向量检索、上下文构建、答案生成",
            "RAG可以显著提高大模型在专业领域的回答质量",
            "RAG系统需要高质量的知识库来支持检索效果",
            
            # 关于Token和成本控制
            "Token是语言模型处理文本的基本单位，每个Token对应一个或多个字符",
            "Token成本控制系统用于管理模型推理的成本和效率",
            "合理的Token预算可以提高模型的推理效果和响应速度",
            "长文本需要更多的Token，会增加模型的计算负担",
            "Prompt工程可以优化Token使用，提高模型的输出质量",
            
            # 关于企业级AI应用
            "企业级AI应用需要考虑安全性、可靠性和合规性",
            "本地部署的LLM可以更好地保护企业数据隐私",
            "AI系统需要定期更新知识库，以保持回答的准确性",
            "企业级AI应用需要建立完善的监控和评估机制",
            "多模态AI可以处理文本、图像、音频等多种数据类型"
        ]
        
        print(f"准备添加 {len(test_data)} 条测试数据")
        
        # 添加数据到Milvus
        vector_store.add_texts(test_data)
        
        # 获取统计信息
        stats = vector_store.get_stats()
        print(f"✅ 数据添加完成，Milvus集合现在包含 {stats} 条记录")
        
    except Exception as e:
        print(f"❌ 添加数据失败: {e}")


if __name__ == "__main__":
    add_rag_test_data()
