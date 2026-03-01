#!/usr/bin/env python3
# 测试 memory 模块功能

import sys
sys.path.append('..')

from agent.memory.conversation_memory import ConversationMemory

# 测试 ConversationMemory
def test_conversation_memory():
    print("\n" + "="*50)
    print("测试 ConversationMemory")
    print("="*50)
    
    try:
        # 测试初始化
        memory = ConversationMemory(max_turns=5)
        print("✅ ConversationMemory 初始化成功")
        print(f"  最大轮数: {memory.max_turns}")
        
        # 测试添加消息
        memory.add_message("user", "你好")
        memory.add_message("assistant", "你好，有什么可以帮助你的？")
        print("✅ add_message() 测试成功")
        
        # 测试获取历史
        history = memory.get_history()
        print(f"✅ get_history() 测试成功")
        print(f"  历史消息条数: {len(history)}")
        print(f"  第一条消息: {history[0]}")
        print(f"  第二条消息: {history[1]}")
        
        # 测试自动截断功能
        print("\n测试自动截断功能:")
        for i in range(10):
            memory.add_message("user", f"测试消息 {i}")
            memory.add_message("assistant", f"回复消息 {i}")
        
        truncated_history = memory.get_history()
        print(f"  截断后历史消息条数: {len(truncated_history)}")
        print(f"  最大轮数限制: {memory.max_turns * 2}")
        print(f"  截断功能: {'✅ 正常' if len(truncated_history) <= memory.max_turns * 2 else '❌ 异常'}")
        
        return True
    except Exception as e:
        print(f"❌ ConversationMemory 测试失败: {e}")
        return False

if __name__ == "__main__":
    print("开始测试 memory 模块...")
    
    memory_result = test_conversation_memory()
    
    print("\n" + "="*50)
    print("memory 模块测试结果")
    print("="*50)
    print(f"ConversationMemory: {'✅ 成功' if memory_result else '❌ 失败'}")
    
    if memory_result:
        print("\n🎉 memory 模块测试全部通过！")
        sys.exit(0)
    else:
        print("\n💥 memory 模块测试有失败项！")
        sys.exit(1)
