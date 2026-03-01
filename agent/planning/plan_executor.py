# agent/planning/plan_executor.py

"""
⭐ 企业级计划执行器
"""

class PlanExecutor:

    def __init__(self, tool_manager, llm_executor):
        self.tool_manager = tool_manager
        self.llm_executor = llm_executor

    def execute(self, steps, original_question):

        results = []

        for step in steps:

            action = step.get("action")
            args = step.get("args", {})

            if action == "llm":

                messages = [
                    {
                        "role": "user",
                        "content": original_question
                    }
                ]

                result = self.llm_executor.ask(messages)

            else:
                result = self.tool_manager.execute(action, args)

            results.append({
                "step": step.get("step"),
                "result": result
            })

        return results
