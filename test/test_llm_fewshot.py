# 测试FewShotManager功能

from agent.llm.fewshot.fewshot_manager import FewShotManager


def test_fewshot_manager():
    """测试FewShotManager功能"""
    print("=== 测试FewShotManager功能 ===")
    
    try:
        # 初始化FewShotManager
        fewshot_manager = FewShotManager()
        print("✅ FewShotManager初始化成功")
        
        # 测试get_examples方法
        print("\n=== 测试get_examples方法 ===")
        
        # 测试customer_service类型
        customer_service_examples = fewshot_manager.get_examples("customer_service")
        print(f"✅ customer_service示例数量: {len(customer_service_examples)}")
        for i, example in enumerate(customer_service_examples):
            print(f"  {i+1}. {example['role']}: {example['content']}")
        
        # 测试tool_call类型
        tool_call_examples = fewshot_manager.get_examples("tool_call")
        print(f"\n✅ tool_call示例数量: {len(tool_call_examples)}")
        for i, example in enumerate(tool_call_examples):
            print(f"  {i+1}. {example['role']}: {example['content']}")
        
        # 测试qa类型
        qa_examples = fewshot_manager.get_examples("qa")
        print(f"\n✅ qa示例数量: {len(qa_examples)}")
        for i, example in enumerate(qa_examples):
            print(f"  {i+1}. {example['role']}: {example['content']}")
        
        # 测试不存在的类型
        non_existent_examples = fewshot_manager.get_examples("non_existent")
        print(f"\n✅ 不存在类型示例数量: {len(non_existent_examples)}")
        
        # 测试get_customer_service_examples方法
        print("\n=== 测试get_customer_service_examples方法 ===")
        legacy_examples = fewshot_manager.get_customer_service_examples()
        print(f"✅ get_customer_service_examples示例数量: {len(legacy_examples)}")
        
        print("\n=== FewShotManager测试完成 ===")
        return True
        
    except Exception as e:
        print(f"❌ FewShotManager测试失败: {e}")
        return False


if __name__ == "__main__":
    test_fewshot_manager()
