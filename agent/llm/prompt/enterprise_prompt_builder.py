# E:\Pycharm\Data\ultimate_ai_agent\agent\llm\prompt\enterprise_prompt_builder.py

class EnterprisePromptBuilder:
    """
    ⭐ 企业级 Prompt 构造器（统一入口）

    职责：
    - 统一管理 System Prompt
    - 注入 RAG Context
    - 拼接历史 Memory
    - 注入 Few-shot 示例
    - 控制推理策略（CoT）

    设计目标：
    ✔ 企业可维护
    ✔ 可扩展 Prompt 架构
    ✔ 支持多推理策略切换
    """

    def build_chat_messages(
            self,
            question,
            context=None,
            history=None,
            few_shots=None,
            enable_cot=False,
            debug=True
    ):

        messages = []

        # =========================
        # ⭐ System Prompt
        # =========================
        system_prompt = self._build_system_prompt(enable_cot)

        messages.append({
            "role": "system",
            "content": system_prompt
        })

        # =========================
        # ⭐ FewShot
        # =========================
        if few_shots:
            messages.extend(few_shots)

        # =========================
        # ⭐ History
        # =========================
        if history:
            messages.extend(history)

        # =========================
        # ⭐ RAG Context（注意：用 user 角色）
        # =========================
        if context:
            messages.append({
                "role": "user",
                "content": f"【知识库参考资料】\n{context}"
            })

        # =========================
        # ⭐ User Question
        # =========================
        messages.append({
            "role": "user",
            "content": question
        })

        # =========================
        # ⭐ Debug 输出
        # =========================
        if debug:
            print("\n========== Prompt Debug ==========")
            for m in messages:
                role = m["role"]
                preview = m["content"][:120].replace("\n", " ")
                print(f"{role.upper()}: {preview}...")
            print("=================================\n")

        return messages

    # =================================
    # ⭐ System Prompt
    # =================================
    def _build_system_prompt(self, enable_cot):

        base = """
    你是企业级AI助手。

    行为规则：
    1. 优先基于知识库回答
    2. 禁止编造不存在的信息
    3. 回答必须结构清晰
    4. 遇到不确定问题必须说明不确定
    """

        if enable_cot:
            base += "\n请在内部进行逐步推理，但最终只输出结论。"

        return base
