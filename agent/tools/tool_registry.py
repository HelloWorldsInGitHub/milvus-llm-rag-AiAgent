# agent/tools/tool_registry.py

"""
⭐ 企业 Tool 注册中心
"""

class ToolRegistry:

    def __init__(self):
        self.tools = {}

    def register(self, name, func, description, args_schema):

        self.tools[name] = {
            "func": func,
            "description": description,
            "args_schema": args_schema
        }

    def get(self, name):
        return self.tools.get(name)

    def list_tool_descriptions(self):

        desc = []

        for name, tool in self.tools.items():

            desc.append(f"""
工具名: {name}
用途: {tool['description']}
参数: {tool['args_schema']}
""")

        return "\n".join(desc)
