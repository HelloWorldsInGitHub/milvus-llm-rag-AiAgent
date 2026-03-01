# 测试LocalLLMAgent功能

from agent.llm.local_llm_agent import LocalLLMAgent


def test_local_llm():
    """测试LocalLLMAgent功能"""
    print("=== 测试LocalLLMAgent功能 ===")
    
    try:
        # 初始化LocalLLMAgent
        model_path = r"E:\LocalModel\Qwen2-1.5B-Instruct"
        llm = LocalLLMAgent(model_path)
        print("✅ LocalLLMAgent初始化成功")
        
        # 测试test方法
        print("\n=== 测试test方法 ===")
        test_result = llm.test()
        if test_result:
            print("✅ test方法测试成功")
        else:
            print("❌ test方法测试失败")
        
        # 测试ask方法
        print("\n=== 测试ask方法 ===")
        test_messages = [
            {"role": "user", "content": "什么是Qwen2？"}
        ]
        response = llm.ask(test_messages, max_new_tokens=150)
        print(f"✅ ask方法测试成功")
        print(f"回复: {response}")
        
        # 测试cleanup方法
        print("\n=== 测试cleanup方法 ===")
        llm.cleanup()
        print("✅ cleanup方法测试成功")
        
        print("\n=== LocalLLMAgent测试完成 ===")
        return True
        
    except Exception as e:
        print(f"❌ LocalLLMAgent测试失败: {e}")
        return False


if __name__ == "__main__":
    test_local_llm()
