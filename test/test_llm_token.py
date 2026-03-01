# 测试TokenBudgetManager功能

from agent.llm.token.token_budget_manager import TokenBudgetManager, TokenEstimator


def test_token_estimator():
    """测试TokenEstimator功能"""
    print("=== 测试TokenEstimator功能 ===")
    
    try:
        # 测试estimate_tokens方法
        test_texts = [
            "",
            "Hello",
            "This is a test sentence.",
            "This is a longer test sentence that should be estimated to have more tokens.",
            "This is an even longer test sentence that should be estimated to have even more tokens. " * 10
        ]
        
        for text in test_texts:
            tokens = TokenEstimator.estimate_tokens(text)
            print(f"Text: '{text[:50]}{'...' if len(text) > 50 else ''}' -> Tokens: {tokens}")
        
        print("✅ TokenEstimator测试成功")
        return True
        
    except Exception as e:
        print(f"❌ TokenEstimator测试失败: {e}")
        return False


def test_token_budget_manager():
    """测试TokenBudgetManager功能"""
    print("\n=== 测试TokenBudgetManager功能 ===")
    
    try:
        # 初始化TokenBudgetManager
        budget_manager = TokenBudgetManager(max_total_tokens=4000)
        print("✅ TokenBudgetManager初始化成功")
        print(f"History预算: {budget_manager.history_budget}")
        print(f"RAG预算: {budget_manager.rag_budget}")
        print(f"Few-shot预算: {budget_manager.fewshot_budget}")
        
        # 测试trim_history方法
        print("\n=== 测试trim_history方法 ===")
        test_history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I'm fine, thank you!"},
            {"role": "user", "content": "This is a very long message that should be trimmed if the budget is exceeded. " * 20}
        ]
        trimmed_history = budget_manager.trim_history(test_history)
        print(f"原始历史消息数量: {len(test_history)}")
        print(f"裁剪后历史消息数量: {len(trimmed_history)}")
        print("✅ trim_history方法测试成功")
        
        # 测试trim_context方法
        print("\n=== 测试trim_context方法 ===")
        test_context = "This is a very long context that should be trimmed if the budget is exceeded. " * 50
        trimmed_context = budget_manager.trim_context(test_context)
        print(f"原始上下文长度: {len(test_context)}")
        print(f"裁剪后上下文长度: {len(trimmed_context)}")
        print("✅ trim_context方法测试成功")
        
        # 测试trim_fewshot方法
        print("\n=== 测试trim_fewshot方法 ===")
        test_fewshot = [
            {"role": "user", "content": "What's 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "What's 3+3?"},
            {"role": "assistant", "content": "6"},
            {"role": "user", "content": "What's 4+4?"},
            {"role": "assistant", "content": "8"},
            {"role": "user", "content": "This is a very long few-shot example that should be trimmed. " * 10},
            {"role": "assistant", "content": "This is a very long few-shot response that should be trimmed. " * 10}
        ]
        trimmed_fewshot = budget_manager.trim_fewshot(test_fewshot)
        print(f"原始few-shot数量: {len(test_fewshot)}")
        print(f"裁剪后few-shot数量: {len(trimmed_fewshot)}")
        print("✅ trim_fewshot方法测试成功")
        
        print("\n=== TokenBudgetManager测试完成 ===")
        return True
        
    except Exception as e:
        print(f"❌ TokenBudgetManager测试失败: {e}")
        return False


def test_all():
    """测试所有token相关功能"""
    print("=== 测试所有token相关功能 ===")
    
    estimator_result = test_token_estimator()
    budget_result = test_token_budget_manager()
    
    if estimator_result and budget_result:
        print("\n✅ 所有token相关功能测试成功")
        return True
    else:
        print("\n❌ 部分token相关功能测试失败")
        return False


if __name__ == "__main__":
    test_all()
