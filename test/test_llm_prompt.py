# 测试EnterprisePromptBuilder功能

from agent.llm.prompt.enterprise_prompt_builder import EnterprisePromptBuilder


def test_enterprise_prompt_builder():
    """测试EnterprisePromptBuilder功能"""
    print("=== 测试EnterprisePromptBuilder功能 ===")
    
    try:
        # 初始化EnterprisePromptBuilder
        prompt_builder = EnterprisePromptBuilder()
        print("✅ EnterprisePromptBuilder初始化成功")
        
        # 测试build_chat_messages方法（基本测试）
        print("\n=== 测试build_chat_messages方法（基本测试） ===")
        test_question = "什么是Qwen2？"
        test_context = "Qwen2是阿里云推出的新一代大语言模型，具有强大的语言理解和生成能力。"
        test_history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"}
        ]
        test_fewshots = [
            {"role": "user", "content": "什么是Milvus？"},
            {"role": "assistant", "content": "Milvus是一个高性能向量数据库，专为AI应用设计。"}
        ]
        
        # 测试不启用CoT
        messages_no_cot = prompt_builder.build_chat_messages(
            question=test_question,
            context=test_context,
            history=test_history,
            few_shots=test_fewshots,
            enable_cot=False
        )
        print(f"✅ build_chat_messages方法测试成功（不启用CoT）")
        print(f"生成的消息数量: {len(messages_no_cot)}")
        
        # 测试启用CoT
        print("\n=== 测试build_chat_messages方法（启用CoT） ===")
        messages_with_cot = prompt_builder.build_chat_messages(
            question=test_question,
            context=test_context,
            history=test_history,
            few_shots=test_fewshots,
            enable_cot=True
        )
        print(f"✅ build_chat_messages方法测试成功（启用CoT）")
        print(f"生成的消息数量: {len(messages_with_cot)}")
        
        # 测试不同参数组合
        print("\n=== 测试不同参数组合 ===")
        
        # 只带问题
        messages_only_question = prompt_builder.build_chat_messages(
            question=test_question,
            debug=False
        )
        print(f"✅ 只带问题测试成功，消息数量: {len(messages_only_question)}")
        
        # 问题+上下文
        messages_question_context = prompt_builder.build_chat_messages(
            question=test_question,
            context=test_context,
            debug=False
        )
        print(f"✅ 问题+上下文测试成功，消息数量: {len(messages_question_context)}")
        
        # 问题+历史
        messages_question_history = prompt_builder.build_chat_messages(
            question=test_question,
            history=test_history,
            debug=False
        )
        print(f"✅ 问题+历史测试成功，消息数量: {len(messages_question_history)}")
        
        # 问题+few-shot
        messages_question_fewshot = prompt_builder.build_chat_messages(
            question=test_question,
            few_shots=test_fewshots,
            debug=False
        )
        print(f"✅ 问题+few-shot测试成功，消息数量: {len(messages_question_fewshot)}")
        
        print("\n=== EnterprisePromptBuilder测试完成 ===")
        return True
        
    except Exception as e:
        print(f"❌ EnterprisePromptBuilder测试失败: {e}")
        return False


if __name__ == "__main__":
    test_enterprise_prompt_builder()
