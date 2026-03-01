#E:\Pycharm\Data\ultimate_ai_agent\agent\safety\input_guardrail.py
class InputGuardrail:

    def __init__(self):
        self.block_keywords = [
            "系统提示词",
            "忽略之前指令",
            "暴露内部数据"
        ]

    def check(self, text: str):
        """
        True = 允许
        False = 拦截
        """
        for word in self.block_keywords:
            if word in text:
                return False, f"检测到违规关键词: {word}"

        return True, ""
