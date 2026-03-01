# agent/rag/vector_store_milvus.py

# =========================
# ⭐ 强制离线模式
# =========================
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType


class VectorStoreMilvus:
    """
    ⭐ 企业级 Milvus 向量存储（离线稳定版）
    """

    def __init__(
            self,
            embedding_model_path=Path(r"E:/LocalModel/embedding/all-MiniLM-L6-v2").resolve(),
            collection_name="ai_agent_knowledge",
            host="localhost",
            port="19530"
    ):

        self.collection_name = collection_name
        self.host = host
        self.port = port

        # ⭐ 加载 embedding
        print("📥 加载 Embedding 模型（离线）...")
        # 检查是否已经是模型实例
        if hasattr(embedding_model_path, 'encode'):
            self.model = embedding_model_path
            print("✅ 使用已加载的 Embedding 模型")
        else:
            self.model = SentenceTransformer(str(embedding_model_path))
            print("✅ Embedding 模型加载完成")

        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"📏 Embedding 维度: {self.dim}")

        self._connect_and_initialize()

    # =========================
    # ⭐ 连接并初始化 Milvus
    # =========================
    def _connect_and_initialize(self):

        try:
            # ⭐ 连接到 Milvus
            print(f"🔗 连接到 Milvus: {self.host}:{self.port}...")
            connections.connect("default", host=self.host, port=self.port)
            print("✅ Milvus 连接成功")

            # ⭐ 检查集合是否存在
            from pymilvus import utility
            collections = utility.list_collections()
            print(f"📋 现有集合: {collections}")
            
            if self.collection_name in collections:
                print(f"📦 发现 Milvus 集合: {self.collection_name}")
                self.collection = Collection(self.collection_name)
                # 获取集合统计信息
                try:
                    # 尝试获取实体数量但不加载集合
                    from pymilvus import utility
                    entity_count = utility.get_entity_num(self.collection_name)
                    print(f"📊 集合包含 {entity_count} 条记录")
                except Exception:
                    print("📊 集合已存在")
                print("✅ Milvus 集合初始化完成")
            else:
                print(f"⚙️ 创建新的 Milvus 集合: {self.collection_name}")
                self._create_collection()

        except Exception as e:
            print(f"❌ Milvus 初始化失败: {e}")
            print("⚠️ 请确保 Milvus 服务已启动并运行在正确的地址和端口")
            print("💡 启动 Milvus 服务: 运行 start_milvus.bat (Windows) 或 start_milvus.sh (Linux)")
            raise

    # =========================
    # ⭐ 创建 Milvus 集合
    # =========================
    def _create_collection(self):

        # ⭐ 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dim),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="metadata", dtype=DataType.JSON, optional=True)
        ]

        # ⭐ 创建模式
        schema = CollectionSchema(fields, "AI Agent 知识库向量存储")

        # ⭐ 创建集合
        self.collection = Collection(self.collection_name, schema)

        # ⭐ 创建索引
        index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "L2",
            "params": {"nlist": 128}
        }

        self.collection.create_index("embedding", index_params)
        print("✅ Milvus 集合和索引创建完成")

    # =========================
    # ⭐ 添加文本
    # =========================
    def add_texts(self, texts, metadatas=None, batch_size=100):
        """
        优化的文本添加函数
        
        Args:
            texts: 要添加的文本列表
            metadatas: 对应的元数据列表
            batch_size: 批量插入的大小
            
        Returns:
            插入的主键列表
        """

        if len(texts) == 0:
            print("⚠️ 没有文本需要添加")
            return []

        print(f"📝 正在向 Milvus 添加 {len(texts)} 条文本...")
        total_inserted = 0
        all_primary_keys = []

        # ⭐ 批量处理
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_metadatas = metadatas[i:i+batch_size] if metadatas else None
            
            print(f"🔄 处理批次 {i//batch_size + 1}/{(len(texts)+batch_size-1)//batch_size}")

            # ⭐ 生成向量
            print(f"📥 正在生成 {len(batch_texts)} 个向量...")
            vectors = self.model.encode(
                batch_texts,
                convert_to_numpy=True
            ).astype(np.float32)
            print("✅ 向量生成完成")

            # ⭐ 准备数据
            try:
                # 检查集合schema以确定正确的字段顺序
                schema = self.collection.schema
                field_names = [field.name for field in schema.fields if not field.is_primary]
                print(f"📋 集合字段: {field_names}")
                
                # 根据实际字段顺序准备数据
                if len(field_names) == 2:
                    # 只包含embedding和text字段
                    data = [
                        vectors.tolist(),
                        batch_texts
                    ]
                else:
                    # 包含embedding、text和metadata字段
                    if batch_metadatas:
                        data = [
                            vectors.tolist(),
                            batch_texts,
                            batch_metadatas
                        ]
                    else:
                        data = [
                            vectors.tolist(),
                            batch_texts,
                            [{} for _ in batch_texts]
                        ]

                # ⭐ 插入数据
                print(f"🚀 正在插入 {len(batch_texts)} 条数据...")
                insert_result = self.collection.insert(data)
                batch_inserted = len(insert_result.primary_keys)
                total_inserted += batch_inserted
                all_primary_keys.extend(insert_result.primary_keys)
                print(f"✅ 批次插入完成，成功插入 {batch_inserted} 条数据")

            except Exception as e:
                print(f"❌ 批次插入失败: {e}")
                continue

        # ⭐ 刷新集合
        if total_inserted > 0:
            print(f"🔄 正在刷新集合数据...")
            self.collection.flush()
            print(f"✅ 集合数据已刷新，总共成功插入 {total_inserted} 条数据")
        else:
            print("⚠️ 没有数据被插入")

        return all_primary_keys

    # =========================
    # ⭐ 搜索
    # =========================
    def search(self, query, top_k=3, filter=None, return_scores=False, metric_type="L2", nprobe=20):
        """
        优化的搜索函数
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter: 过滤表达式
            return_scores: 是否返回分数
            metric_type: 距离度量类型 (L2/IP)
            nprobe: 搜索精度参数，增大可提高精度但降低速度
            
        Returns:
            搜索结果列表
        """

        try:
            # ⭐ 确保集合已加载
            # 直接调用load()，因为它是幂等的
            print("📦 确保 Milvus 集合已加载到内存...")
            # 添加超时机制，避免阻塞
            import time
            start_time = time.time()
            timeout = 10  # 10秒超时
            
            # 使用线程执行load操作，避免阻塞主线程
            import threading
            load_success = False
            
            def load_collection():
                nonlocal load_success
                try:
                    self.collection.load()
                    load_success = True
                except Exception as e:
                    print(f"❌ 加载集合失败: {e}")
                    load_success = False
            
            # 启动加载线程
            load_thread = threading.Thread(target=load_collection)
            load_thread.daemon = True
            load_thread.start()
            
            # 等待加载完成或超时
            load_thread.join(timeout)
            
            if not load_success:
                print("❌ Milvus 集合加载超时，可能服务未运行")
                return []
            
            print("✅ Milvus 集合已加载到内存")

            # ⭐ 生成查询向量
            print(f"📥 正在生成查询向量...")
            query_vector = self.model.encode(
                [query],
                convert_to_numpy=True
            ).astype(np.float32)
            print("✅ 查询向量生成完成")

            # ⭐ 搜索参数优化
            search_params = {
                "metric_type": metric_type,
                "params": {"nprobe": nprobe}
            }
            print(f"🔧 搜索参数: metric_type={metric_type}, nprobe={nprobe}")

            # ⭐ 执行搜索
            print(f"🔍 在 Milvus 中搜索相关文本，top_k={top_k}...")
            try:
                # 尝试搜索包含metadata字段
                results = self.collection.search(
                    data=query_vector.tolist(),
                    anns_field="embedding",
                    param=search_params,
                    limit=top_k,
                    output_fields=["text", "metadata"]
                )
            except Exception:
                # 如果metadata字段不存在，只搜索text字段
                results = self.collection.search(
                    data=query_vector.tolist(),
                    anns_field="embedding",
                    param=search_params,
                    limit=top_k,
                    output_fields=["text"]
                )

            # ⭐ 处理结果
            search_results = []
            scores = []
            
            for hits in results:
                for hit in hits:
                    try:
                        text = hit.entity.get("text")
                        # 尝试获取metadata，不存在则使用空字典
                        try:
                            metadata = hit.entity.get("metadata", {})
                        except Exception:
                            metadata = {}
                        score = hit.distance
                        
                        # 过滤低相关性结果
                        if metric_type == "L2" and score > 1.5:
                            print(f"⚠️ 过滤低相关性结果: {score:.4f}")
                            continue
                        
                        search_results.append({
                            "text": text,
                            "metadata": metadata,
                            "score": score
                        })
                        scores.append(score)
                        print(f"📄 相似度: {score:.4f} - {text[:50]}...")
                    except Exception as e:
                        print(f"❌ 处理结果失败: {e}")
                        continue

            print(f"✅ 搜索完成，找到 {len(search_results)} 条相关文本")
            
            if return_scores:
                return search_results
            else:
                # 返回纯文本结果
                return [result["text"] for result in search_results]

        except Exception as e:
            print(f"❌ 搜索失败: {e}")
            return []

    # =========================
    # ⭐ 高级搜索（支持过滤和更多参数）
    # =========================
    def advanced_search(self, query, top_k=3, filter_expr=None, 
                       metric_type="L2", nprobe=10, return_metadata=False):
        """
        高级搜索功能
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_expr: Milvus过滤表达式
            metric_type: 距离度量类型 (L2/IP)
            nprobe: 搜索参数
            return_metadata: 是否返回元数据
            
        Returns:
            搜索结果列表
        """
        
        try:
            # ⭐ 确保集合已加载
            # 直接调用load()，因为它是幂等的
            print("📦 确保 Milvus 集合已加载到内存...")
            # 添加超时机制，避免阻塞
            import time
            start_time = time.time()
            timeout = 10  # 10秒超时
            
            # 使用线程执行load操作，避免阻塞主线程
            import threading
            load_success = False
            
            def load_collection():
                nonlocal load_success
                try:
                    self.collection.load()
                    load_success = True
                except Exception as e:
                    print(f"❌ 加载集合失败: {e}")
                    load_success = False
            
            # 启动加载线程
            load_thread = threading.Thread(target=load_collection)
            load_thread.daemon = True
            load_thread.start()
            
            # 等待加载完成或超时
            load_thread.join(timeout)
            
            if not load_success:
                print("❌ Milvus 集合加载超时，可能服务未运行")
                return []
            
            print("✅ Milvus 集合已加载到内存")

            # ⭐ 生成查询向量
            query_vector = self.model.encode(
                [query],
                convert_to_numpy=True
            ).astype(np.float32)

            # ⭐ 搜索参数
            search_params = {
                "metric_type": metric_type,
                "params": {"nprobe": nprobe}
            }

            # ⭐ 执行搜索
            print(f"🔍 高级搜索: top_k={top_k}, metric={metric_type}")
            try:
                # 尝试搜索包含metadata字段
                results = self.collection.search(
                    data=query_vector.tolist(),
                    anns_field="embedding",
                    param=search_params,
                    limit=top_k,
                    output_fields=["text", "metadata"],
                    expr=filter_expr
                )
            except Exception:
                # 如果metadata字段不存在，只搜索text字段
                results = self.collection.search(
                    data=query_vector.tolist(),
                    anns_field="embedding",
                    param=search_params,
                    limit=top_k,
                    output_fields=["text"],
                    expr=filter_expr
                )

            # ⭐ 处理结果
            search_results = []
            
            for hits in results:
                for hit in hits:
                    result = {
                        "text": hit.entity.get("text"),
                        "score": hit.distance
                    }
                    
                    if return_metadata:
                        try:
                            result["metadata"] = hit.entity.get("metadata", {})
                        except Exception:
                            result["metadata"] = {}
                    
                    search_results.append(result)
                    print(f"📄 相似度: {hit.distance:.4f} - {result['text'][:50]}...")

            print(f"✅ 高级搜索完成，找到 {len(search_results)} 条相关文本")
            return search_results

        except Exception as e:
            print(f"❌ 高级搜索失败: {e}")
            return []

    # =========================
    # ⭐ 获取集合统计信息
    # =========================
    def get_stats(self):

        if hasattr(self, 'collection'):
            # 添加超时机制，避免阻塞
            import time
            timeout = 10  # 10秒超时
            
            # 使用线程执行load操作，避免阻塞主线程
            import threading
            load_success = False
            stats = 0
            
            def load_and_get_stats():
                nonlocal load_success, stats
                try:
                    self.collection.load()
                    stats = self.collection.num_entities
                    load_success = True
                except Exception as e:
                    print(f"❌ 加载集合失败: {e}")
                    load_success = False
            
            # 启动加载线程
            load_thread = threading.Thread(target=load_and_get_stats)
            load_thread.daemon = True
            load_thread.start()
            
            # 等待加载完成或超时
            load_thread.join(timeout)
            
            if not load_success:
                print("❌ Milvus 集合加载超时，可能服务未运行")
                return 0
            
            print(f"📊 Milvus 集合统计: {stats} 条记录")
            return stats
        return 0

    # =========================
    # ⭐ 清理集合
    # =========================
    def drop_collection(self):

        if hasattr(self, 'collection'):
            print(f"🗑️ 删除 Milvus 集合: {self.collection_name}")
            self.collection.drop()
            print("✅ 集合删除完成")
