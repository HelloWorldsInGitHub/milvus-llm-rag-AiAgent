# agent/tools/tool_manager.py

from agent.tools.tool_registry import ToolRegistry


class ToolManager:

    def __init__(self):

        self.registry = ToolRegistry()

        # ===== 注册企业工具 =====
        self._register_tools()

    # =====================
    # ⭐ 注册企业工具
    # =====================
    def _register_tools(self):

        self.registry.register(
            name="get_weather",
            func=self.get_weather,
            description="查询城市天气",
            args_schema={"city": "string"}
        )

    # =====================
    # ⭐ Tool 执行
    # =====================
    def execute(self, name, args):

        tool = self.registry.get(name)

        if not tool:
            raise Exception(f"工具不存在: {name}")

        return tool["func"](**args)

    # =====================
    # ⭐ 给 LLM 看
    # =====================
    def get_tools_description(self):
        return self.registry.list_tool_descriptions()

    # =====================
    # ⭐ 示例工具
    # =====================
    def get_weather(self, city):
        return f"{city} 当前温度 25 度"
