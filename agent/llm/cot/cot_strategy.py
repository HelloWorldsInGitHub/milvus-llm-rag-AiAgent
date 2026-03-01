# E:\Pycharm\Data\ultimate_ai_agent\agent\llm\cot\cot_strategy.py

class CoTStrategy:
    """
    ⭐ 企业级 CoT 推理策略管理器
    支持：
    - CoT开关控制
    - 长短推理模板
    - Token友好
    """

    def build_cot_prompt(
        self,
        question,
        level="auto",
        enable=True
    ):
        """
        level:
            short  简短推理
            long   详细推理
            auto   自动选择
        """

        if not enable:
            return question

        # ===== 自动等级判断（极简版）=====
        if level == "auto":
            if len(question) < 30:
                level = "short"
            else:
                level = "long"

        # ===== 短推理 =====
        if level == "short":
            return f"""
请简要推理并回答：
问题：{question}

只输出最终答案。
"""

        # ===== 长推理 =====
        if level == "long":
            return f"""
请逐步推理：
问题：{question}

推理步骤：
1. 理解问题
2. 分析关键点
3. 推导答案

最后只输出最终答案。
"""

        return question

