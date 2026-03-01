# agent/rag/reranker.py
"""
⭐ Reranker 模块
作用：
对向量检索结果再次排序，选最相关内容
"""

from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(self,
                 model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                 top_k=3):

        print("正在加载 Reranker 模型...")

        self.model = CrossEncoder(model_name)
        self.top_k = top_k

        print("Reranker 加载完成")

    # =========================
    def rerank(self, query, docs):

        if len(docs) == 0:
            return docs

        pairs = [(query, doc) for doc in docs]

        scores = self.model.predict(pairs)

        scored_docs = list(zip(docs, scores))

        scored_docs.sort(key=lambda x: x[1], reverse=True)

        reranked_docs = [doc for doc, score in scored_docs[:self.top_k]]

        return reranked_docs
