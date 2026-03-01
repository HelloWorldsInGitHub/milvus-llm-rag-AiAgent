from pymilvus import connections, utility, Collection, FieldSchema, CollectionSchema, DataType

# 替换为你的虚拟机 IP（比如 192.168.1.50）
VM_IP = "192.168.1.50"
PORT = 19530

try:
    # 1. 连接 Milvus（v2.x 语法不变）
    connections.connect(alias="default", host=VM_IP, port=PORT)
    print("✅ 连接 Milvus 成功！")

    # 2. 定义集合名称
    coll_name = "test_rag_collection"

    # 3. 检查集合是否存在（v2.x 保留 utility.has_collection）
    if not utility.has_collection(coll_name):
        # 4. 定义字段架构（v2.x 必须用 FieldSchema 类）
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768)
        ]
        # 5. 定义集合架构（v2.x 用 CollectionSchema 类）
        schema = CollectionSchema(fields=fields, description="RAG 测试集合")

        # 6. 创建集合（v2.x 核心修改：用 Collection 类而非 utility.create_collection）
        coll = Collection(name=coll_name, schema=schema)
        print(f"✅ 创建 RAG 测试集合 {coll_name} 成功！")
    else:
        # 如果集合已存在，直接加载
        coll = Collection(coll_name)
        print(f"ℹ️ 测试集合 {coll_name} 已存在，直接加载")

    # 7. 插入测试数据（v2.x 语法）
    data = [
        [1],  # id 字段（必须和定义的 INT64 匹配）
        ["Milvus 向量数据库部署成功"],  # text 字段
        [[0.1] * 768]  # embedding 字段（768 维向量）
    ]
    insert_result = coll.insert(data)
    coll.flush()  # 刷盘确保数据持久化
    print(f"✅ 插入测试数据成功，主键 ID：{insert_result.primary_keys}")

    # 8. 加载集合并查询（v2.x 语法）
    coll.load()
    # 查询语法：expr 过滤条件 + output_fields 指定返回字段
    results = coll.query(expr="id=1", output_fields=["text", "embedding"])
    print(f"✅ 查询结果：{results}")

    # 9. 可选：删除测试集合（如需清理）
    # utility.drop_collection(coll_name)
    # print(f"ℹ️ 已删除测试集合 {coll_name}")

    # 10. 断开连接
    connections.disconnect("default")
    print("🎉 所有测试完成，Milvus 功能正常！")

except Exception as e:
    print(f"❌ 操作失败：{e}")
    print("\n快速排查：")
    print(f"1. 确认虚拟机 IP 正确：{VM_IP}")
    print("2. 确认 pymilvus 版本：pip show pymilvus（需 >=2.0.0）")
    print("3. 确认 Milvus 容器正常运行：docker-compose ps")