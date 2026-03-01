# scripts/build_vector_store.py

# =========================
# ⭐ 强制离线模式
# =========================
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
from pathlib import Path
import glob
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# =========================
# ⭐ 配置区
# =========================
DATA_DIR = r"../data/docs"
INDEX_PATH = r"../data/faiss.index"
DOC_STORE_PATH = r"../data/doc_store.pkl"

EMBEDDING_MODEL_PATH = Path(r"E:/LocalModel/embedding/all-MiniLM-L6-v2").resolve()

# =========================
# ⭐ 读取文档
# =========================
texts = []

for file_path in glob.glob(os.path.join(DATA_DIR, "*.txt")):

    with open(file_path, "r", encoding="utf-8") as f:

        content = f.read()

        for line in content.split("\n"):
            line = line.strip()
            if line:
                texts.append(line)

print(f"📄 读取文本段数: {len(texts)}")

if len(texts) == 0:
    raise Exception("没有读取到任何文本！")

# =========================
# ⭐ 加载 Embedding 模型
# =========================
print("📥 加载 Embedding 模型（离线）...")
model = SentenceTransformer(str(EMBEDDING_MODEL_PATH))
print("✅ Embedding 模型加载完成")

# =========================
# ⭐ 向量化
# =========================
print("🧠 正在生成向量...")
embeddings = model.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True
).astype(np.float32)

# =========================
# ⭐ 创建 FAISS
# =========================
print("📦 创建 FAISS 索引...")

dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

# =========================
# ⭐ 保存
# =========================
print("💾 保存索引...")

faiss.write_index(index, INDEX_PATH)

with open(DOC_STORE_PATH, "wb") as f:
    pickle.dump(texts, f)

print("✅ 向量库构建完成")
print("索引路径:", INDEX_PATH)
print("文本库路径:", DOC_STORE_PATH)
