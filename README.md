# Ultimate AI Agent 项目文档

## 🎬 基于PyTorch的RAG(Milvus)+LLM AI智能客服演示
<!-- 点击图片跳转到视频播放页 -->
[![AI智能客服演示封面](https://via.placeholder.com/800x450?text=AI智能客服演示)](https://github.com/user-attachments/assets/a1afbf55-ea97-4e7e-a650-1fc0cb09106b)
*点击上方图片查看完整演示视频*

## 📋 项目概述

## 📋 项目概述

Ultimate AI Agent 是一个企业级 AI 代理系统，具有以下核心功能：

- **本地 LLM 执行**：支持离线运行的大语言模型
- **RAG 检索增强**：集成知识库，提高模型回答的准确性
- **多轮对话记忆**：保持对话上下文，提供连贯的交互体验
- **任务规划**：智能分解和执行复杂任务
- **安全防护**：内置输入输出安全检查
- **工具集成**：可扩展的工具系统

## 📁 项目结构

```
├── agent/                 # 核心代理模块
│   ├── core/              # 核心管理模块
│   ├── llm/               # 大语言模型相关
│   ├── memory/            # 对话记忆
│   ├── planning/          # 任务规划
│   ├── rag/               # 检索增强生成
│   │   ├── vector_store_faiss.py   # FAISS 向量存储
│   │   ├── vector_store_milvus.py  # Milvus 向量存储
│   │   └── local_rag.py            # 本地 RAG 实现
│   ├── safety/            # 安全防护
│   └── tools/             # 工具系统
├── data/                  # 数据目录
│   └── docs/              # 知识库文档
├── scripts/               # 脚本工具
├── templates/             # 模板文件
├── app.py                 # 应用入口
├── config.py              # 配置文件
├── requirements.txt       # 依赖管理
├── docker-compose.yml     # Milvus 部署配置
├── start_milvus.bat       # 启动 Milvus 服务
└── stop_milvus.bat        # 停止 Milvus 服务
```

## 🚀 快速开始

### 1. 环境准备

#### 基本依赖

```bash
# 安装 Python 依赖
pip install -r requirements.txt
```

#### 模型准备

- **Embedding 模型**：默认使用 `all-MiniLM-L6-v2`，需要下载到本地
  - 下载地址：https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
  - 放置路径：`E:/LocalModel/embedding/all-MiniLM-L6-v2`（可在代码中修改）

- **LLM 模型**：根据需要选择合适的本地模型

### 2. 启动服务

#### 启动 Web 服务

```bash
python app.py
```

#### 启动 Milvus 服务（可选，用于向量存储）

- **Windows 系统**：
  ```bash
  # 双击运行
  start_milvus.bat
  ```

- **Linux 系统**：
  ```bash
  # 赋予执行权限
  chmod +x start_milvus.sh
  # 运行脚本
  ./start_milvus.sh
  ```

## 📚 Milvus 向量存储集成

### 1. Milvus 简介

Milvus 是一个专为 AI 应用设计的向量数据库，具有以下特点：

- **高性能**：专为向量搜索优化
- **可扩展**：支持大规模向量数据
- **易用性**：提供简单直观的 API
- **可靠性**：支持持久化存储

### 2. Milvus 部署

#### 使用 Docker Compose 部署

1. **确保已安装 Docker**
   - 下载地址：https://www.docker.com/get-started

2. **启动 Milvus 服务**
   ```bash
   # 双击运行
   start_milvus.bat
   ```

3. **验证服务状态**
   ```bash
   docker-compose ps
   ```

4. **停止 Milvus 服务**
   - **Windows 系统**：
     ```bash
     # 双击运行
     stop_milvus.bat
     ```
   
   - **Linux 系统**：
     ```bash
     # 赋予执行权限
     chmod +x stop_milvus.sh
     # 运行脚本
     ./stop_milvus.sh
     ```

### 3. 使用 Milvus 向量存储

#### 在代码中使用

```python
from agent.rag.local_rag import LocalRAG

# 使用 Milvus 向量存储
rag = LocalRAG(
    docs_path="data/knowledge_docs",
    vector_store="milvus",  # 选择 Milvus 存储
    milvus_host="localhost",
    milvus_port="19530",
    milvus_collection="ai_agent_knowledge"
)

# 查询知识库
results = rag.query("如何使用这个系统？", top_k=3)
```

#### 构建知识库索引

```python
# 构建索引（首次使用时自动调用）
rag.build_index()
```

### 4. Milvus 存储 vs FAISS 存储

| 特性 | Milvus | FAISS |
|------|--------|-------|
| 存储方式 | 持久化存储 | 本地文件 |
| 可扩展性 | 支持大规模数据 | 适合中小规模数据 |
| 部署要求 | 需要 Docker | 无特殊要求 |
| 性能 | 高（专业向量数据库） | 中（内存索引） |
| 易用性 | 需启动服务 | 即插即用 |

## 🔧 配置说明

### 核心配置

- **embedding_model_path**：Embedding 模型路径
- **vector_store**：向量存储类型（"faiss" 或 "milvus"）
- **milvus_host**：Milvus 服务地址
- **milvus_port**：Milvus 服务端口
- **milvus_collection**：Milvus 集合名称

### 环境变量

```bash
# 强制离线模式（已在代码中设置）
TRANSFORMERS_OFFLINE=1
HF_DATASETS_OFFLINE=1
```

## 📝 使用示例

### 基本使用

```python
from agent.rag.local_rag import LocalRAG

# 初始化 RAG（使用默认 FAISS 存储）
rag = LocalRAG()

# 查询知识库
results = rag.query("公司的核心产品是什么？")
print(results)
```

### 使用 Milvus 存储

```python
from agent.rag.local_rag import LocalRAG

# 初始化 RAG（使用 Milvus 存储）
rag = LocalRAG(vector_store="milvus")

# 构建索引（首次使用）
rag.build_index()

# 查询知识库
results = rag.query("公司的核心产品是什么？")
print(results)
```

## 🧪 模块测试

### LM 模块测试

LM 模块（Language Model 模块）负责大语言模型的调用和管理，包含以下子模块：

#### 1. local_llm_agent.py
- **功能**：本地大语言模型调用器，支持 Qwen2 模型
- **测试结果**：✅ 成功
- **测试项**：
  - 模块导入成功
  - 所有必要方法存在（__init__, ask, test, cleanup）
  - 支持 GPU/CPU 自动切换
  - 支持 4bit 量化解决显存不足问题

#### 2. token_budget_manager.py
- **功能**：Token 预算管理器，控制各部分 Token 使用
- **测试结果**：✅ 成功
- **测试项**：
  - Token 估算功能正常
  - History 裁剪功能正常
  - RAG Context 裁剪功能正常
  - Few-shot 裁剪功能正常

#### 3. enterprise_prompt_builder.py
- **功能**：企业级 Prompt 构造器，统一管理各种 Prompt 元素
- **测试结果**：✅ 成功
- **测试项**：
  - 构建基本 Chat Messages 功能正常
  - 支持 CoT 推理策略
  - 支持不同参数组合（问题、上下文、历史、few-shot）

#### 4. fewshot_manager.py
- **功能**：Few-shot 示例管理器，提供不同类型的示例
- **测试结果**：✅ 成功
- **测试项**：
  - 获取 customer_service 示例功能正常
  - 获取 tool_call 示例功能正常
  - 获取 qa 示例功能正常
  - 兼容旧代码接口

#### 5. cot_strategy.py
- **功能**：CoT（Chain of Thought）推理策略管理器
- **测试结果**：✅ 成功
- **测试项**：
  - 短推理提示词生成功能正常
  - 长推理提示词生成功能正常
  - 自动推理级别选择功能正常
  - CoT 开关控制功能正常

### 其他模块测试

#### 1. 核心模块（agent/core/）
- **enterprise_agent_manager.py**：企业级 Agent 总控制器，协调各个模块的工作
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - try_parse_tool_call() 方法正常
    - try_parse_plan() 方法正常
    - 集成了所有必要的组件

- **llm_executor.py**：LLM 执行器，提供稳定的模型调用
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - ask() 方法正常
    - 重试机制正常
    - 超时保护正常
    - 返回值安全保护正常

#### 2. 记忆模块（agent/memory/）
- **conversation_memory.py**：对话记忆管理器，保存对话历史
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - add_message() 方法正常
    - get_history() 方法正常
    - 自动截断功能正常（最多保存 max_turns*2 条消息）

#### 3. 规划模块（agent/planning/）
- **task_planner.py**：任务规划器，分解复杂任务
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - build_plan_prompt() 方法正常
    - plan() 方法正常

- **plan_parser.py**：计划解析器，解析规划结果
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - parse() 方法正常
    - 容错处理正常（无效计划返回空列表）

- **plan_executor.py**：计划执行器，执行多步骤任务
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - execute() 方法正常
    - 支持执行 LLM 步骤
    - 支持执行工具步骤

#### 4. 安全模块（agent/safety/）
- **input_guardrail.py**：输入安全检查，过滤危险输入
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - check() 方法正常
    - 正常输入通过检查
    - 违规输入被正确拦截

- **output_guardrail.py**：输出安全检查，过滤危险输出
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - check() 方法正常
    - 正常输出通过检查
    - 违规输出被正确拦截

#### 5. 工具模块（agent/tools/）
- **tool_manager.py**：工具管理器，管理各种工具
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - execute() 方法正常
    - get_tools_description() 方法正常
    - 内置工具（get_weather, query_order）正常工作

- **tool_registry.py**：工具注册中心，注册可用工具
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块初始化成功
    - register() 方法正常
    - get() 方法正常
    - list_tool_descriptions() 方法正常

#### 6. RAG 模块（agent/rag/）
- **vector_store_faiss.py**：FAISS 向量存储实现
  - **测试结果**：✅ 成功
  - **测试项**：
    - 模块导入成功
    - 类结构完整（支持 add_texts, search, save, load 方法）

- **其他 RAG 组件**：
  - **DocumentLoader**：✅ 导入成功
  - **Reranker**：✅ 导入成功
  - **TextSplitter**：✅ 导入成功
  - **VectorStoreMilvus**：✅ 导入成功

### 模块功能总结

| 模块 | 主要功能 | 测试状态 |
|------|----------|----------|
| **LM** | 大语言模型调用和管理 | ✅ 全部通过 |
| **Core** | 核心控制和协调 | ✅ 全部通过 |
| **Memory** | 对话历史管理 | ✅ 全部通过 |
| **Planning** | 任务规划和执行 | ✅ 全部通过 |
| **Safety** | 输入输出安全检查 | ✅ 全部通过 |
| **Tools** | 工具管理和执行 | ✅ 全部通过 |
| **RAG** | 检索增强生成 | ✅ 全部通过 |

所有模块均已测试完成，功能正常，可以正常使用。

## 🛠️ 开发指南

### 添加新的向量存储实现

1. 在 `agent/rag/` 目录下创建新的向量存储实现文件
2. 实现与 `VectorStoreFAISS` 或 `VectorStoreMilvus` 相同的接口
3. 在 `local_rag.py` 中添加对新存储的支持

### 扩展知识库

1. 在 `data/docs/` 目录下添加新的文档文件（.txt 或 .md 格式）
2. 重新构建索引：`rag.build_index()`

## 📊 性能优化

### 1. 向量存储选择

- **小规模数据**（< 10,000 条）：推荐使用 FAISS，部署简单，性能足够
- **大规模数据**（> 10,000 条）：推荐使用 Milvus，支持更好的扩展性

### 2. 索引优化

- **FAISS**：可考虑使用 IVF 索引提高搜索速度
- **Milvus**：可调整索引参数，如 nlist、nprobe 等

### 3. 模型选择

- **Embedding 模型**：根据性能和精度需求选择合适的模型
- **LLM 模型**：选择适合本地运行的轻量级模型

## 🔍 故障排查

### Milvus 服务启动失败

1. **检查 Docker 是否运行**：确保 Docker 服务已启动
2. **检查端口占用**：确保 19530 和 9091 端口未被占用
3. **查看日志**：`docker-compose logs milvus`

### 向量存储连接失败

1. **FAISS**：检查索引文件路径是否正确
2. **Milvus**：检查服务是否启动，地址和端口是否正确

### 知识库构建失败

1. **检查文档路径**：确保 `docs_path` 指向正确的目录
2. **检查文档格式**：确保文档为 .txt 或 .md 格式
3. **检查文档内容**：确保文档不为空

## 📞 支持与反馈

- **问题反馈**：请在项目仓库提交 Issue
- **功能请求**：欢迎提出新功能建议
- **贡献代码**：欢迎提交 Pull Request

## 📄 许可证

本项目采用 MIT 许可证。

## 🤝 贡献

- 欢迎提交 Issue 和 Pull Request
- 请遵循项目的代码风格和提交规范
- 提交前请确保代码通过测试

---

**Ultimate AI Agent** - 为企业级 AI 应用提供强大的本地解决方案
