# agent/planning/task_planner.py

"""
⭐ 企业级任务规划器
职责：
让 LLM 把复杂问题拆成步骤计划
"""

class TaskPlanner:

    def __init__(self, llm_executor):
        self.llm_executor = llm_executor

    def build_plan_prompt(self, question, tools_desc):

        return [
            {
                "role": "system",
                "content": f"""
你是企业任务规划AI。

你需要把用户任务拆成步骤。

可用工具：
{tools_desc}

输出必须是 JSON：

{{
  "steps":[
    {{
      "step":1,
      "action":"tool_name or llm",
      "args":{{}}
    }}
  ]
}}
"""
            },
            {
                "role": "user",
                "content": question
            }
        ]

    def plan(self, question, tools_desc):

        messages = self.build_plan_prompt(question, tools_desc)

        plan_text = self.llm_executor.ask(messages)

        return plan_text
