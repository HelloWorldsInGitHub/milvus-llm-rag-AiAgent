#!/usr/bin/env python3
# 测试 planning 模块功能

import sys
sys.path.append('..')

from agent.planning.task_planner import TaskPlanner
from agent.planning.plan_parser import PlanParser
from agent.planning.plan_executor import PlanExecutor

# 模拟 LLMExecutor 类
class MockLLMExecutor:
    def ask(self, messages):
        return '{"steps": [{"step": 1, "action": "llm", "args": {}}, {"step": 2, "action": "test_tool", "args": {"param": "value"}}]}'

# 模拟 ToolManager 类
class MockToolManager:
    def execute(self, tool_name, args):
        return f"工具 {tool_name} 执行结果: {args}"

# 测试 TaskPlanner
def test_task_planner():
    print("\n" + "="*50)
    print("测试 TaskPlanner")
    print("="*50)
    
    try:
        mock_llm_executor = MockLLMExecutor()
        planner = TaskPlanner(mock_llm_executor)
        print("✅ TaskPlanner 初始化成功")
        
        # 测试构建计划提示
        test_question = "如何使用Python计算1+1？"
        test_tools = "test_tool: 测试工具"
        messages = planner.build_plan_prompt(test_question, test_tools)
        print("✅ build_plan_prompt() 测试成功")
        print(f"  提示消息条数: {len(messages)}")
        
        # 测试生成计划
        plan_text = planner.plan(test_question, test_tools)
        print("✅ plan() 测试成功")
        print(f"  生成的计划: {plan_text}")
        
        return True
    except Exception as e:
        print(f"❌ TaskPlanner 测试失败: {e}")
        return False

# 测试 PlanParser
def test_plan_parser():
    print("\n" + "="*50)
    print("测试 PlanParser")
    print("="*50)
    
    try:
        parser = PlanParser()
        print("✅ PlanParser 初始化成功")
        
        # 测试解析有效计划
        test_plan = '{"steps": [{"step": 1, "action": "llm"}, {"step": 2, "action": "test_tool"}]}'
        steps = parser.parse(test_plan)
        print("✅ parse() 测试成功")
        print(f"  解析出的步骤数: {len(steps)}")
        print(f"  第一步: {steps[0]}")
        
        # 测试解析无效计划
        test_invalid_plan = "无效的计划文本"
        invalid_steps = parser.parse(test_invalid_plan)
        print(f"✅ 解析无效计划测试成功")
        print(f"  无效计划返回: {invalid_steps}")
        
        return True
    except Exception as e:
        print(f"❌ PlanParser 测试失败: {e}")
        return False

# 测试 PlanExecutor
def test_plan_executor():
    print("\n" + "="*50)
    print("测试 PlanExecutor")
    print("="*50)
    
    try:
        mock_tool_manager = MockToolManager()
        mock_llm_executor = MockLLMExecutor()
        executor = PlanExecutor(mock_tool_manager, mock_llm_executor)
        print("✅ PlanExecutor 初始化成功")
        
        # 测试执行计划
        test_steps = [
            {"step": 1, "action": "llm", "args": {}},
            {"step": 2, "action": "test_tool", "args": {"param": "value"}}
        ]
        test_question = "测试问题"
        results = executor.execute(test_steps, test_question)
        print("✅ execute() 测试成功")
        print(f"  执行结果数: {len(results)}")
        print(f"  第一个结果: {results[0]}")
        print(f"  第二个结果: {results[1]}")
        
        return True
    except Exception as e:
        print(f"❌ PlanExecutor 测试失败: {e}")
        return False

if __name__ == "__main__":
    print("开始测试 planning 模块...")
    
    planner_result = test_task_planner()
    parser_result = test_plan_parser()
    executor_result = test_plan_executor()
    
    print("\n" + "="*50)
    print("planning 模块测试结果")
    print("="*50)
    print(f"TaskPlanner: {'✅ 成功' if planner_result else '❌ 失败'}")
    print(f"PlanParser: {'✅ 成功' if parser_result else '❌ 失败'}")
    print(f"PlanExecutor: {'✅ 成功' if executor_result else '❌ 失败'}")
    
    if planner_result and parser_result and executor_result:
        print("\n🎉 planning 模块测试全部通过！")
        sys.exit(0)
    else:
        print("\n💥 planning 模块测试有失败项！")
        sys.exit(1)
