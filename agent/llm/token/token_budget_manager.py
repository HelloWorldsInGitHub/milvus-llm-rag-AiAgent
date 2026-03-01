# E:\Pycharm\Data\ultimate_ai_agent\agent\llm\token\token_budget_manager.py

"""
⭐ 企业级 Token Budget 控制器

控制：
✅ History Token 限制
✅ RAG Context Token 限制
✅ Few-shot Token 限制
✅ 总 Token 预算控制

企业设计目标：
- 降低推理成本
- 避免 Prompt 过长导致模型性能下降
- 提高系统稳定性
"""


class TokenEstimator:
    """
    ⭐ 企业常用 Token 估算器
    不精确，但速度极快
    """

    @staticmethod
    def estimate_tokens(text: str) -> int:
        if not text:
            return 0

        # ⭐ 企业经验公式
        return max(1, len(text) // 4)


class TokenBudgetManager:

    def __init__(
        self,
        max_total_tokens=4000,
        history_ratio=0.3,
        rag_ratio=0.4,
        fewshot_ratio=0.2
    ):
        """
        ⭐ 企业预算分配

        total = 4000
        history = 30%
        rag = 40%
        fewshot = 20%
        预留 10% 给 question + system
        """

        self.max_total_tokens = max_total_tokens

        self.history_budget = int(max_total_tokens * history_ratio)
        self.rag_budget = int(max_total_tokens * rag_ratio)
        self.fewshot_budget = int(max_total_tokens * fewshot_ratio)

        self.estimator = TokenEstimator()

    # ==============================
    # ⭐ History 裁剪
    # ==============================
    def trim_history(self, history_messages):

        if not history_messages:
            return []

        total = 0
        result = []

        # ⭐ 从后往前保留（企业真实写法）
        for msg in reversed(history_messages):
            tokens = self.estimator.estimate_tokens(msg.get("content", ""))

            if total + tokens > self.history_budget:
                break

            result.append(msg)
            total += tokens

        return list(reversed(result))

    # ==============================
    # ⭐ RAG Context 裁剪
    # ==============================
    def trim_context(self, context_text: str):

        if not context_text:
            return ""

        tokens = self.estimator.estimate_tokens(context_text)

        if tokens <= self.rag_budget:
            return context_text

        # ⭐ 按字符裁剪（企业常用快速方案）
        max_chars = self.rag_budget * 4
        return context_text[:max_chars]

    # ==============================
    # ⭐ Few-shot 裁剪
    # ==============================
    def trim_fewshot(self, fewshot_messages):

        if not fewshot_messages:
            return []

        total = 0
        result = []

        for msg in fewshot_messages:
            tokens = self.estimator.estimate_tokens(msg.get("content", ""))

            if total + tokens > self.fewshot_budget:
                break

            result.append(msg)
            total += tokens

        return result
