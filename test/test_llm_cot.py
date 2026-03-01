# 测试CoTStrategy功能

from agent.llm.cot.cot_strategy import CoTStrategy


def test_cot_strategy():
    """测试CoTStrategy功能"""
    print("=== 测试CoTStrategy功能 ===")
    
    try:
        # 初始化CoTStrategy
        cot_strategy = CoTStrategy()
        print("✅ CoTStrategy初始化成功")
        
        # 测试build_cot_prompt方法
        print("\n=== 测试build_cot_prompt方法 ===")
        
        # 测试短推理
        test_question_short = "什么是Qwen2？"
        short_prompt = cot_strategy.build_cot_prompt(test_question_short, level="short", enable=True)
        print("✅ 短推理测试成功")
        print(f"短推理提示词: {short_prompt}")
        
        # 测试长推理
        test_question_long = "请详细解释RAG的工作原理以及它如何提高大语言模型的性能。"
        long_prompt = cot_strategy.build_cot_prompt(test_question_long, level="long", enable=True)
        print("\n✅ 长推理测试成功")
        print(f"长推理提示词: {long_prompt}")
        
        # 测试自动推理
        print("\n=== 测试自动推理级别 ===")
        # 短问题
        auto_short_prompt = cot_strategy.build_cot_prompt(test_question_short, level="auto", enable=True)
        print("✅ 自动推理（短问题）测试成功")
        print(f"自动推理（短问题）提示词: {auto_short_prompt}")
        
        # 长问题
        auto_long_prompt = cot_strategy.build_cot_prompt(test_question_long, level="auto", enable=True)
        print("\n✅ 自动推理（长问题）测试成功")
        print(f"自动推理（长问题）提示词: {auto_long_prompt}")
        
        # 测试禁用CoT
        disabled_prompt = cot_strategy.build_cot_prompt(test_question_short, enable=False)
        print("\n✅ 禁用CoT测试成功")
        print(f"禁用CoT提示词: {disabled_prompt}")
        
        print("\n=== CoTStrategy测试完成 ===")
        return True
        
    except Exception as e:
        print(f"❌ CoTStrategy测试失败: {e}")
        return False


if __name__ == "__main__":
    test_cot_strategy()
