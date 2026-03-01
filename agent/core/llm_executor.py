# E:\Pycharm\Data\ultimate_ai_agent\agent\core\llm_executor.py
import time


class LLMExecutor:
    """
    ⭐ 企业级 LLM 执行器（稳定 + 可观测 + 调试版）

    功能：
    - Retry 重试机制
    - Timeout 超时控制
    - 调用耗时统计
    - 返回值安全保护
    - 企业日志链路
    """

    def __init__(self, llm, retry_times=2, timeout=60):
        self.llm = llm
        self.retry_times = retry_times
        self.timeout = timeout

        print("🧠 LLMExecutor 初始化完成")
        print(f"   Retry次数: {retry_times}")
        print(f"   Timeout秒: {timeout}")

    # =========================
    # ⭐ 主调用入口
    # =========================
    def ask(self, messages):

        print("\n🤖 LLMExecutor.ask 调用开始")

        # ===== 基本输入检查 =====
        if not messages:
            raise Exception("LLM messages为空")

        print("📦 Messages条数:", len(messages))

        last_error = None

        for i in range(self.retry_times):

            try:
                print(f"\n🔁 LLM调用尝试 {i+1}/{self.retry_times}")

                start = time.time()

                result = self.llm.ask(messages)

                cost = time.time() - start

                print(f"⏱ LLM耗时: {round(cost, 2)} 秒")

                # ===== 超时保护 =====
                if cost > self.timeout:
                    raise Exception(f"LLM Timeout 超过 {self.timeout}s")

                # ===== None保护 =====
                if result is None:
                    raise Exception("LLM返回None")

                # ===== 强制转字符串（企业真实会做）=====
                if not isinstance(result, str):
                    print("⚠ LLM返回非字符串，自动转换")
                    result = str(result)

                print("✅ LLM调用成功")
                print("📏 返回长度:", len(result))

                return result

            except Exception as e:
                last_error = e
                print(f"❌ LLM异常: {e}")
                print(f"[LLM Retry {i+1}]")

        print("💥 LLM多次失败，最终抛异常")
        raise last_error
