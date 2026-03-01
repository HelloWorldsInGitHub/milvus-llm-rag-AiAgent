from typing import Dict, List


class MilvusManager:
    """Milvus 向量数据库操作封装类（适配 384 维 Embedding）"""

    def __init__(self, uri: str = "http://192.168.1.100:19530"):
        """初始化连接"""
        self.client = MilvusClient(uri=uri)
        self.default_dim = 384  # 适配你的 Embedding 维度
        self.default_index_params = {
            "field_name": "embedding",
            "index_type": "IVF_FLAT",
            "metric_type": "L2",  # 可改为 COSINE（余弦相似度）
            "params": {"nlist": 128}
        }

    def create_collection(
            self,
            collection_name: str,
            drop_exist: bool = True,
            dim: int = None,
            index_params: Dict = None
    ):
        """
        创建集合（含向量索引）
        :param collection_name: 集合名
        :param drop_exist: 是否删除已存在的同名集合
        :param dim: 向量维度（默认 384）
        :param index_params: 索引参数（默认使用类内配置）
        """
        # 处理默认参数
        dim = dim or self.default_dim
        index_params = index_params or self.default_index_params

        # 删除已存在的集合
        if drop_exist and self.client.has_collection(collection_name):
            self.client.drop_collection(collection_name)
            print(f"⚠️ 已删除同名集合：{collection_name}")

        # 定义 schema
        schema = [
            {"name": "id", "type": DataType.INT64, "is_primary": True, "auto_id": False},
            {"name": "text", "type": DataType.VARCHAR, "max_length": 512},
            {"name": "embedding", "type": DataType.FLOAT_VECTOR, "dim": dim}
        ]

        # 创建集合 + 索引
        self.client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=self.client.prepare_index_params(**index_params)
        )
        print(f"✅ 集合 {collection_name} 创建成功（维度：{dim}）")

    def insert_data(self, collection_name: str, data: List[Dict]) -> Dict:
        """
        插入数据
        :param collection_name: 集合名
        :param data: 数据列表，格式：[{"id": 1, "text": "...", "embedding": [0.1,0.2,...]}]
        :return: 插入结果（含插入数量）
        """
        if not self.client.has_collection(collection_name):
            raise ValueError(f"集合 {collection_name} 不存在，请先创建")

        result = self.client.insert(collection_name=collection_name, data=data)
        print(f"✅ 插入 {result['insert_count']} 条数据成功")
        return result

    def update_data(self, collection_name: str, data: List[Dict]) -> None:
        """更新数据（按主键 id）"""
        if not self.client.has_collection(collection_name):
            raise ValueError(f"集合 {collection_name} 不存在，请先创建")

        self.client.update(collection_name=collection_name, data=data)
        print(f"✅ 更新 {len(data)} 条数据成功")

    def query_by_scalar(self, collection_name: str, filter: str, output_fields: List[str]) -> List[Dict]:
        """按标量条件查询（如 id、text）"""
        if not self.client.has_collection(collection_name):
            raise ValueError(f"集合 {collection_name} 不存在，请先创建")

        result = self.client.query(
            collection_name=collection_name,
            filter=filter,
            output_fields=output_fields
        )
        print(f"📌 标量查询结果（{len(result)} 条）：")
        return result

    def search_by_vector(
            self,
            collection_name: str,
            query_embedding: List[float],
            limit: int = 2,
            output_fields: List[str] = ["id", "text"]
    ) -> List[Dict]:
        """向量相似度检索（核心功能）"""
        if not self.client.has_collection(collection_name):
            raise ValueError(f"集合 {collection_name} 不存在，请先创建")

        result = self.client.search(
            collection_name=collection_name,
            data=[query_embedding],
            limit=limit,
            search_params={"nprobe": 10},
            output_fields=output_fields
        )
        # 格式化结果（简化返回结构）
        formatted_result = []
        for idx, item in enumerate(result[0]):
            formatted_result.append({
                "rank": idx + 1,
                "id": item["id"],
                "text": item["text"],
                "distance": item["distance"]
            })
        print(f"📌 向量检索结果（Top{limit}）：")
        return formatted_result

    def delete_data(self, collection_name: str, filter: str) -> Dict:
        """按条件删除数据"""
        if not self.client.has_collection(collection_name):
            raise ValueError(f"集合 {collection_name} 不存在，请先创建")

        result = self.client.delete(collection_name=collection_name, filter=filter)
        print(f"✅ 删除 {result['delete_count']} 条数据成功")
        return result

    def get_collection_stats(self, collection_name: str) -> Dict:
        """获取集合统计信息（数据量等）"""
        return self.client.get_collection_stats(collection_name)

    def drop_collection(self, collection_name: str) -> None:
        """删除集合"""
        if self.client.has_collection(collection_name):
            self.client.drop_collection(collection_name)
            print(f"✅ 集合 {collection_name} 已删除")
        else:
            print(f"⚠️ 集合 {collection_name} 不存在")

    def close(self):
        """关闭连接"""
        self.client.close()
        print("🔌 Milvus 连接已关闭")