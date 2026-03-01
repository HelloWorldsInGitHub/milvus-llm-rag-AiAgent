from pymilvus import MilvusClient, DataType
import numpy as np
from typing import List, Dict, Any, Optional
from MilvusManager import MilvusManager
if __name__ == "__main__":
    # 1. 实例化 Milvus 管理器（适配你的服务器地址）
    milvus = MilvusManager(uri="http://192.168.1.100:19530")

    # 2. 创建集合（384 维，默认配置）
    collection_name = "my_embedding_collection"
    milvus.create_collection(collection_name)

    # 3. 插入测试数据
    test_data = [
        {"id": 1, "text": "Milvus 是开源向量数据库", "embedding": np.random.rand(384).tolist()},
        {"id": 2, "text": "向量数据库用于 AI 语义检索", "embedding": np.random.rand(384).tolist()},
        {"id": 3, "text": "384 维 Embedding 适配文本向量化", "embedding": np.random.rand(384).tolist()}
    ]
    milvus.insert_data(collection_name, test_data)

    # 4. 标量查询（按 id 过滤）
    query_result = milvus.query_by_scalar(collection_name, filter="id in [1,2]", output_fields=["id", "text"])
    print(query_result)

    # 5. 向量检索（Top2 相似结果）
    query_embedding = np.random.rand(384).tolist()  # 替换为你的真实 Embedding
    search_result = milvus.search_by_vector(collection_name, query_embedding, limit=2)
    print(search_result)

    # 6. 更新数据
    update_data = [{"id": 2, "text": "向量数据库是大模型的核心组件", "embedding": np.random.rand(384).tolist()}]
    milvus.update_data(collection_name, update_data)

    # 7. 删除数据
    milvus.delete_data(collection_name, filter="id = 3")

    # 8. 查看数据量
    stats = milvus.get_collection_stats(collection_name)
    print(f"当前数据量：{stats['row_count']}")

    # 9. 清理（可选）
    # milvus.drop_collection(collection_name)
    # milvus.close()


