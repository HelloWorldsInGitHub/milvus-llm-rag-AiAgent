#!/usr/bin/env python3
# 测试 tools 模块功能

import sys
sys.path.append('..')

from agent.tools.tool_manager import ToolManager
from agent.tools.tool_registry import ToolRegistry

# 测试 ToolRegistry
def test_tool_registry():
    print("\n" + "="*50)
    print("测试 ToolRegistry")
    print("="*50)
    
    try:
        registry = ToolRegistry()
        print("✅ ToolRegistry 初始化成功")
        
        # 测试注册工具
        def test_func(param):
            return f"测试函数结果: {param}"
        
        registry.register(
            name="test_tool",
            func=test_func,
            description="测试工具",
            args_schema={"param": "string"}
        )
        print("✅ register() 测试成功")
        
        # 测试获取工具
        tool = registry.get("test_tool")
        print("✅ get() 测试成功")
        print(f"  工具名称: test_tool")
        print(f"  工具描述: {tool['description']}")
        
        # 测试列出工具描述
        descriptions = registry.list_tool_descriptions()
        print("✅ list_tool_descriptions() 测试成功")
        print(f"  工具描述: {descriptions.strip()}")
        
        return True
    except Exception as e:
        print(f"❌ ToolRegistry 测试失败: {e}")
        return False

# 测试 ToolManager
def test_tool_manager():
    print("\n" + "="*50)
    print("测试 ToolManager")
    print("="*50)
    
    try:
        manager = ToolManager()
        print("✅ ToolManager 初始化成功")
        
        # 测试获取工具描述
        tools_desc = manager.get_tools_description()
        print("✅ get_tools_description() 测试成功")
        print(f"  工具描述包含: {'get_weather' if 'get_weather' in tools_desc else '无get_weather'}")
        print(f"  工具描述包含: {'query_order' if 'query_order' in tools_desc else '无query_order'}")
        
        # 测试执行工具
        weather_result = manager.execute("get_weather", {"city": "北京"})
        print("✅ execute() 测试成功")
        print(f"  get_weather 结果: {weather_result}")
        
        order_result = manager.execute("query_order", {"order_id": "12345"})
        print(f"  query_order 结果: {order_result}")
        
        return True
    except Exception as e:
        print(f"❌ ToolManager 测试失败: {e}")
        return False

if __name__ == "__main__":
    print("开始测试 tools 模块...")
    
    registry_result = test_tool_registry()
    manager_result = test_tool_manager()
    
    print("\n" + "="*50)
    print("tools 模块测试结果")
    print("="*50)
    print(f"ToolRegistry: {'✅ 成功' if registry_result else '❌ 失败'}")
    print(f"ToolManager: {'✅ 成功' if manager_result else '❌ 失败'}")
    
    if registry_result and manager_result:
        print("\n🎉 tools 模块测试全部通过！")
        sys.exit(0)
    else:
        print("\n💥 tools 模块测试有失败项！")
        sys.exit(1)
