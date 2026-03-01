# agent/rag/query_rewrite.py
"""
⭐ Query Rewrite 模块
作用：
把用户模糊问题 → 改写成更适合向量检索的问题
"""

class QueryRewriter:

    def __init__(self, llm):
        """
        llm: 复用本地大模型
        """
        self.llm = llm

    def rewrite(self, question, history):
        """
        ⭐ 使用 LLM 改写 Query
        """

        system_prompt = """
你是查询改写助手。

任务：
把用户问题改写成：
- 语义完整
- 适合知识库检索
- 不要改变问题本意

如果问题已经完整，直接返回原问题。
"""

        messages = [
            {"role": "system", "content": system_prompt}
        ]

        # 加入历史
        messages.extend(history[-4:])

        messages.append({
            "role": "user",
            "content": f"请改写这个问题用于知识库检索：{question}"
        })

        rewritten = self.llm.ask(messages)

        return rewritten.strip()
