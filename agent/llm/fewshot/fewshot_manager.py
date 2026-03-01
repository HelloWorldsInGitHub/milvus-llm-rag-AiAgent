# E:\Pycharm\Data\ultimate_ai_agent\agent\llm\fewshot\fewshot_manager.py

class FewShotManager:
    """
    ⭐ 企业级 Few-shot 管理器
    支持：
    - 多任务 FewShot 分类
    - 动态获取
    - 未来支持向量检索 FewShot
    """

    def __init__(self):

        # ===== FewShot 分类池 =====
        self.examples = {
        }

    # =============================
    # ⭐ 主入口
    # =============================
    def get_examples(self, task_type="customer_service"):

        return self.examples.get(task_type, [])

    # =============================
    # ⭐ 兼容旧代码（重要）
    # =============================
    def get_customer_service_examples(self):
        return self.get_examples("customer_service")

