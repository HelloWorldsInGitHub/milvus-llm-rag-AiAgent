# =========================
# ⭐ 强制离线模式
# =========================
import os
from pathlib import Path  # 新增这行，导入Path类
# 强化离线模式配置
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"  # 新增：完全禁用HuggingFace Hub网络请求
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(Path(r"E:/LocalModel/embedding"))  # 指定本地模型目录
from pathlib import Path
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer


class VectorStoreFAISS:
    """
    ⭐ 企业级 FAISS 向量存储（离线稳定版）
    """

    def __init__(
            self,
            embedding_model_path=Path(r"E:/LocalModel/embedding/all-MiniLM-L6-v2").resolve(),
            faiss_index_path="data/faiss.index",
            metadata_path="data/faiss_meta.pkl"
    ):

        self.faiss_index_path = faiss_index_path
        self.metadata_path = metadata_path

        # ⭐ 自动创建目录
        os.makedirs(os.path.dirname(faiss_index_path), exist_ok=True)

        # ⭐ 加载 embedding（修复：移除local_files_only参数，改用离线环境变量保证离线加载）
        print("📥 加载 Embedding 模型（离线）...")
        # 关键修复：移除local_files_only参数，sentence_transformers不支持这个参数
        self.model = SentenceTransformer(str(embedding_model_path))
        # 强制设置模型到GPU（如果可用）
        self.model = self.model.to("cuda" if faiss.get_num_gpus() > 0 else "cpu")
        print("✅ Embedding 加载完成")

        self.index = None
        self.metadata = []

        if os.path.exists(faiss_index_path) and os.path.exists(metadata_path):
            self.load()
        else:
            dim = self.model.get_sentence_embedding_dimension()
            # 优化：支持GPU的话使用GPU索引
            if faiss.get_num_gpus() > 0:
                self.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, faiss.IndexFlatL2(dim))
            else:
                self.index = faiss.IndexFlatL2(dim)
            print("🆕 创建新的 FAISS 索引")

    # =========================
    # ⭐ 添加文本
    # =========================
    def add_texts(self, texts):

        if len(texts) == 0:
            return

        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False  # 关闭进度条，适合生产环境
        ).astype(np.float32)

        self.index.add(vectors)
        self.metadata.extend(texts)

        self.save()

    # =========================
    # ⭐ 搜索
    # =========================
    def search(self, query, top_k=3):

        if self.index is None or len(self.metadata) == 0:
            return []

        vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            show_progress_bar=False
        ).astype(np.float32)

        distances, indices = self.index.search(vector, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if 0 <= idx < len(self.metadata):
                # 返回更丰富的信息：文本+距离
                results.append({
                    "text": self.metadata[idx],
                    "distance": float(distances[0][i])
                })

        return results

    # =========================
    # ⭐ 保存
    # =========================
    def save(self):
        # 如果是GPU索引，先转CPU再保存
        if faiss.get_num_gpus() > 0 and hasattr(self.index, "index"):
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            faiss.write_index(cpu_index, self.faiss_index_path)
        else:
            faiss.write_index(self.index, self.faiss_index_path)

        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

    # =========================
    # ⭐ 加载
    # =========================
    def load(self):
        self.index = faiss.read_index(self.faiss_index_path)
        # 如果有GPU，加载到GPU
        if faiss.get_num_gpus() > 0:
            self.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, self.index)

        with open(self.metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        print(f"📚 已加载 {len(self.metadata)} 条向量数据")