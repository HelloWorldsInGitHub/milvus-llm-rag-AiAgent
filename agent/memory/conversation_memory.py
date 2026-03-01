# agent/memory/conversation_memory.py

class ConversationMemory:
    """
    保存对话历史，实现多轮对话。
    """
    def __init__(self, max_turns=5):
        self.max_turns = max_turns
        self.history = []

    def add_message(self, role, content):
        self.history.append({"role": role, "content": content})
        # 只保留最近 max_turns 轮
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns*2:]

    def get_history(self):
        """
        返回历史消息列表，用于生成上下文
        """
        return self.history
