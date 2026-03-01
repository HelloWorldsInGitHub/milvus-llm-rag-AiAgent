# E:\Pycharm\Data\ultimate_ai_agent\agent\core\enterprise_agent_manager.py
import json


# ===== Prompt / 推理策略 =====
from agent.llm.prompt.enterprise_prompt_builder import EnterprisePromptBuilder
from agent.llm.fewshot.fewshot_manager import FewShotManager
from agent.llm.cot.cot_strategy import CoTStrategy

# ===== ⭐ Token 成本控制 =====
from agent.llm.token.token_budget_manager import TokenBudgetManager

# ===== 企业安全系统 =====
from agent.safety.input_guardrail import InputGuardrail
from agent.safety.output_guardrail import OutputGuardrail
from agent.core.llm_executor import LLMExecutor

# ===== 企业 Tool 系统 =====
from agent.tools.tool_manager import ToolManager

# ===== ⭐ 企业 Planning 系统 =====
from agent.planning.task_planner import TaskPlanner
from agent.planning.plan_parser import PlanParser
from agent.planning.plan_executor import PlanExecutor


class EnterpriseAgentManager:
    """
    ⭐ 企业级 Agent 总控制器（调试增强稳定版）
    """

    def __init__(self, llm, vector_store, memory):

        print("🧩 初始化 EnterpriseAgentManager")

        # =========================
        # ⭐ 核心依赖注入
        # =========================
        self.llm = llm
        self.vector_store = vector_store
        self.memory = memory

        # =========================
        # ⭐ Prompt 工程系统
        # =========================
        self.prompt_builder = EnterprisePromptBuilder()
        self.fewshot_manager = FewShotManager()
        self.cot = CoTStrategy()

        # =========================
        # ⭐ Token 成本控制系统
        # =========================
        self.token_manager = TokenBudgetManager(
            max_total_tokens=4000
        )

        # =========================
        # ⭐ 企业安全系统
        # =========================
        self.input_guard = InputGuardrail()
        self.output_guard = OutputGuardrail()

        # =========================
        # ⭐ 企业 LLM 执行器
        # =========================
        self.llm_executor = LLMExecutor(
            llm=self.llm,
            retry_times=2,
            timeout=60
        )

        # =========================
        # ⭐ Tool 系统
        # =========================
        self.tool_manager = ToolManager()

        # =========================
        # ⭐ Planning 系统
        # =========================
        self.task_planner = TaskPlanner(self.llm_executor)
        self.plan_parser = PlanParser()

        self.plan_executor = PlanExecutor(
            self.tool_manager,
            self.llm_executor
        )

        print("✅ EnterpriseAgentManager 初始化完成")

    # =============================
    # ⭐ Tool JSON 解析器（增强校验）
    # =============================
    def try_parse_tool_call(self, text):

        try:
            data = json.loads(text)

            if not isinstance(data, dict):
                return None

            if "tool" in data:
                if "args" in data and not isinstance(data["args"], dict):
                    data["args"] = {}
                return data

        except Exception:
            pass

        return None

    # =============================
    # ⭐ Planning JSON 解析器
    # =============================
    def try_parse_plan(self, text):

        try:
            data = json.loads(text)

            if isinstance(data, dict) and "steps" in data:
                return data["steps"]

        except Exception:
            pass

        return None

    # =================================
    # ⭐ 企业主问答流程（稳定调试版）
    # =================================
    def ask(self, question):

        print("\n==============================")
        print("🚀 ASK 开始")
        print("用户问题:", question)

        # =========================
        # ⭐ Step 0：输入安全检测
        # =========================
        print("🛡 Step0 输入安全检测")

        ok, reason = self.input_guard.check(question)

        if not ok:
            print("❌ 输入被拦截:", reason)
            return f"请求被安全系统拦截: {reason}"

        # =========================
        # ⭐ Step 1：Memory
        # =========================
        print("🧠 Step1 Memory读取")

        try:
            history = self.memory.get_history() or []
        except Exception as e:
            print("⚠ Memory读取失败:", e)
            history = []

        print("Memory条数:", len(history))

        history = self.token_manager.trim_history(history)

        # =========================
        # ⭐ Step 2：RAG
        # =========================
        print("📚 Step2 RAG检索")

        docs = []

        try:
            docs = self.vector_store.search(question, top_k=3) or []
        except Exception as e:
            print("⚠ RAG异常:", e)

        print("命中文档数:", len(docs))

        context = "\n".join(docs) if docs else "无相关知识库资料"
        context = self.token_manager.trim_context(context)

        # =========================
        # ⭐ Step 3：Few-shot
        # =========================
        print("🎯 Step3 FewShot")

        try:
            few_shots = self.fewshot_manager.get_customer_service_examples() or []
        except Exception as e:
            print("⚠ FewShot加载失败:", e)
            few_shots = []

        print("FewShot条数:", len(few_shots))

        few_shots = self.token_manager.trim_fewshot(few_shots)

        # =========================
        # ⭐ Step 4：Prompt
        # =========================
        print("🧩 Step4 Prompt构造")

        messages = self.prompt_builder.build_chat_messages(
            question=question,
            context=context,
            history=history,
            few_shots=few_shots,
            enable_cot=True
        )

        print("Prompt消息数:", len(messages))

        # =========================
        # ⭐ Step 5：Planning
        # =========================
        print("🧭 Step5 Planning")

        try:

            tools_desc = self.tool_manager.get_tools_description()

            # 在Planning中加入RAG检索的结果，让LLM基于检索结果生成计划
            plan_text = self.task_planner.plan(
                f"{question}\n\n相关信息: {context}",
                tools_desc
            )

            print("Planning输出:", str(plan_text)[:200])

            steps = self.try_parse_plan(plan_text)

            if steps:
                print("✅ 多步骤任务")

                execution_results = self.plan_executor.execute(
                    steps,
                    question
                )

                # 检查执行结果是否合理
                if len(execution_results) > 0 and "当前温度" in str(execution_results):
                    print("⚠️ 检测到不合理的执行结果，降级为普通推理")
                    answer = self.llm_executor.ask(messages)
                else:
                    answer = str(execution_results)

            else:
                print("➡ 普通推理")
                answer = self.llm_executor.ask(messages)

        except Exception as e:
            print("❌ Planning失败，降级普通推理:", e)
            answer = self.llm_executor.ask(messages)

        # =========================
        # ⭐ Step 6：Tool Calling
        # =========================
        print("🛠 Step6 Tool解析")

        tool_call = self.try_parse_tool_call(answer)

        if tool_call:

            tool_name = tool_call.get("tool")
            tool_args = tool_call.get("args", {})

            print("调用Tool:", tool_name)

            try:
                tool_result = self.tool_manager.execute(
                    tool_name,
                    tool_args
                )

                tool_messages = [
                    {
                        "role": "system",
                        "content": "总结工具执行结果"
                    },
                    {
                        "role": "user",
                        "content": str(tool_result)
                    }
                ]

                answer = self.llm_executor.ask(tool_messages)

            except Exception as e:
                answer = f"工具执行失败: {str(e)}"

        # =========================
        # ⭐ Step 7：输出安全
        # =========================
        print("🛡 Step7 输出安全")

        ok, reason = self.output_guard.check(answer)

        if not ok:
            print("❌ 输出被拦截")
            return "回答被安全系统拦截"

        # =========================
        # ⭐ Step 8：Memory写入
        # =========================
        print("💾 Step8 Memory写入")

        try:
            self.memory.add_message("user", question)
            self.memory.add_message("assistant", answer)
        except Exception as e:
            print("⚠ Memory写入失败:", e)

        print("✅ ASK 完成")
        print("==============================\n")

        return answer
