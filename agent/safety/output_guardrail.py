#E:\Pycharm\Data\ultimate_ai_agent\agent\safety\output_guardrail.py
class OutputGuardrail:

    def __init__(self):
        self.block_keywords = [
            "公司内部机密",
            "数据库密码"
        ]

    def check(self, text: str):

        for word in self.block_keywords:
            if word in text:
                return False, "输出包含敏感信息"

        return True, ""
