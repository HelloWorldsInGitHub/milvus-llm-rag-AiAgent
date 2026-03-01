# agent/rag/local_rag.py

# =========================
# ⭐ 强制离线模式
# =========================
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
from pathlib import Path
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from .vector_store_milvus import VectorStoreMilvus


# =========================
# ⭐ 多轮对话记忆
# =========================
class ConversationMemory:

    def __init__(self, max_turns=5):
        self.max_turns = max_turns
        self.history = []

    def add_message(self, role, content):
        self.history.append({"role": role, "content": content})

        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns * 2:]

    def get_history(self):
        return self.history


# =========================
# ⭐ 企业级 Local RAG
# =========================
class LocalRAG:

    def __init__(
        self,
        docs_path="data/knowledge_docs",
        embedding_model_path=Path("E:/LocalModel/embedding/all-MiniLM-L6-v2").resolve(),
        index_path="data/faiss.index",
        doc_store_path="data/doc_store.pkl",
        vector_store="faiss",  # 支持 "faiss" 或 "milvus"
        milvus_host="localhost",
        milvus_port="19530",
        milvus_collection="ai_agent_knowledge"
    ):

        self.docs_path = docs_path
        self.index_path = index_path
        self.doc_store_path = doc_store_path
        self.vector_store = vector_store
        self.milvus_host = milvus_host
        self.milvus_port = milvus_port
        self.milvus_collection = milvus_collection

        print("📥 正在加载 Embedding 模型（离线）...")
        self.embedder = SentenceTransformer(str(embedding_model_path),local_files_only=True)
        print("✅ Embedding 模型加载完成")

        self.index = None
        self.doc_texts = []
        self.milvus_store = None

        print(f"🔧 初始化向量存储: {vector_store}")
        self._load_or_build()

    # =========================
    # ⭐ 优先加载索引
    # =========================
    def _load_or_build(self):

        print(f"🔍 开始加载或构建索引 (vector_store={self.vector_store})...")
        
        if self.vector_store == "milvus":
            print("🔧 使用 Milvus 向量存储")
            print(f"📋 Milvus 配置: host={self.milvus_host}, port={self.milvus_port}, collection={self.milvus_collection}")
            
            self.milvus_store = VectorStoreMilvus(
                embedding_model_path=self.embedder,
                collection_name=self.milvus_collection,
                host=self.milvus_host,
                port=self.milvus_port
            )
            print("✅ Milvus 向量存储初始化完成")
        else:
            print("🔧 使用 FAISS 向量存储")
            print(f"📁 FAISS 索引路径: {self.index_path}")
            print(f"📁 文档存储路径: {self.doc_store_path}")
            
            if os.path.exists(self.index_path) and os.path.exists(self.doc_store_path):
                print("📦 发现本地索引，直接加载...")

                self.index = faiss.read_index(self.index_path)

                with open(self.doc_store_path, "rb") as f:
                    self.doc_texts = pickle.load(f)

                print(f"✅ 知识库索引加载完成，包含 {len(self.doc_texts)} 条文档")
            else:
                print("⚙️ 未发现索引，开始构建...")
                self.build_index()

    # =========================
    # ⭐ 构建向量索引
    # =========================
    def build_index(self):

        texts = []

        if not os.path.exists(self.docs_path):
            raise Exception(f"知识库路径不存在: {self.docs_path}")

        for file in os.listdir(self.docs_path):

            file_path = os.path.join(self.docs_path, file)

            if file.endswith(".txt") or file.endswith(".md"):

                with open(file_path, "r", encoding="utf-8") as f:
                    texts.append(f.read())

        if len(texts) == 0:
            raise Exception("知识库为空！")

        self.doc_texts = texts

        if self.vector_store == "milvus":
            print("🧠 使用 Milvus 构建索引...")
            if self.milvus_store:
                self.milvus_store.add_texts(texts)
            else:
                raise Exception("Milvus 存储未初始化")
            print("✅ Milvus 知识库索引构建完成")
        else:
            print("🧠 正在生成向量...")
            embeddings = self.embedder.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=True
            )

            dim = embeddings.shape[1]

            self.index = faiss.IndexFlatL2(dim)
            self.index.add(embeddings.astype(np.float32))

            print("💾 正在保存索引...")
            faiss.write_index(self.index, self.index_path)

            with open(self.doc_store_path, "wb") as f:
                pickle.dump(self.doc_texts, f)

            print("✅ FAISS 知识库索引构建完成")

    # =========================
    # ⭐ 查询
    # =========================
    def query(self, question, top_k=3):

        if self.vector_store == "milvus":
            if not self.milvus_store:
                raise Exception("Milvus 存储未初始化")
            print(f"🔍 使用 Milvus 查询，top_k={top_k}...")
            results = self.milvus_store.search(question, top_k)
            print(f"✅ Milvus 查询完成，找到 {len(results)} 条结果")
            return results
        else:
            if self.index is None:
                raise Exception("FAISS 索引未加载")

            q_vec = self.embedder.encode(
                [question],
                convert_to_numpy=True
            ).astype(np.float32)

            D, I = self.index.search(q_vec, top_k)

            results = []

            for idx in I[0]:
                if idx < len(self.doc_texts):
                    results.append(self.doc_texts[idx])

            print(f"✅ FAISS 查询完成，找到 {len(results)} 条结果")
            return results
