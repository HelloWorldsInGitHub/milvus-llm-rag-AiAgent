#!/usr/bin/env python3
# 测试 core 模块功能

import sys
sys.path.append('..')

from agent.core.enterprise_agent_manager import EnterpriseAgentManager
from agent.core.llm_executor import LLMExecutor

# 模拟 LLM 类
class MockLLM:
    def ask(self, messages):
        return "这是模拟的LLM回答"

# 模拟 Vector Store 类
class MockVectorStore:
    def search(self, query, top_k=3):
        return ["文档1内容", "文档2内容"]

# 模拟 Memory 类
class MockMemory:
    def get_history(self):
        return []
    
    def add_message(self, role, content):
        pass

# 测试 LLMExecutor
def test_llm_executor():
    print("\n" + "="*50)
    print("测试 LLMExecutor")
    print("="*50)
    
    try:
        mock_llm = MockLLM()
        executor = LLMExecutor(mock_llm, retry_times=2, timeout=60)
        
        test_messages = [{"role": "user", "content": "你好"}]
        response = executor.ask(test_messages)
        
        print("✅ LLMExecutor 初始化成功")
        print("✅ LLMExecutor.ask() 测试成功")
        print(f"  响应: {response}")
        
        return True
    except Exception as e:
        print(f"❌ LLMExecutor 测试失败: {e}")
        return False

# 测试 EnterpriseAgentManager
def test_enterprise_agent_manager():
    print("\n" + "="*50)
    print("测试 EnterpriseAgentManager")
    print("="*50)
    
    try:
        mock_llm = MockLLM()
        mock_vector_store = MockVectorStore()
        mock_memory = MockMemory()
        
        manager = EnterpriseAgentManager(mock_llm, mock_vector_store, mock_memory)
        
        print("✅ EnterpriseAgentManager 初始化成功")
        
        # 测试工具调用解析
        test_tool_json = '{"tool": "test_tool", "args": {"param": "value"}}'
        tool_call = manager.try_parse_tool_call(test_tool_json)
        print(f"✅ try_parse_tool_call() 测试成功: {tool_call}")
        
        # 测试计划解析
        test_plan_json = '{"steps": [{"tool": "step1"}, {"tool": "step2"}]}'
        plan = manager.try_parse_plan(test_plan_json)
        print(f"✅ try_parse_plan() 测试成功: {plan}")
        
        return True
    except Exception as e:
        print(f"❌ EnterpriseAgentManager 测试失败: {e}")
        return False

if __name__ == "__main__":
    print("开始测试 core 模块...")
    
    llm_executor_result = test_llm_executor()
    manager_result = test_enterprise_agent_manager()
    
    print("\n" + "="*50)
    print("core 模块测试结果")
    print("="*50)
    print(f"LLMExecutor: {'✅ 成功' if llm_executor_result else '❌ 失败'}")
    print(f"EnterpriseAgentManager: {'✅ 成功' if manager_result else '❌ 失败'}")
    
    if llm_executor_result and manager_result:
        print("\n🎉 core 模块测试全部通过！")
        sys.exit(0)
    else:
        print("\n💥 core 模块测试有失败项！")
        sys.exit(1)
