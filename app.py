import torch
import os
from flask import Flask, request, jsonify, render_template
from agent.llm.local_llm_agent import LocalLLMAgent
from agent.rag.vector_store_milvus import VectorStoreMilvus
from agent.core.enterprise_agent_manager import EnterpriseAgentManager
from agent.memory.conversation_memory import ConversationMemory

# 全局环境配置
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 指定使用第一个GPU
torch.backends.cudnn.benchmark = True  # 加速CUDA运算

# 初始化Flask应用
app = Flask(__name__)

# 全局变量
vector_store = None
llm = None
memory = None
agent_manager = None


def init_services():
    """初始化服务"""
    global vector_store, llm, memory, agent_manager
    print("=== Ultimate AI Agent 启动 ===")

    # 初始化Milvus向量库
    try:
        vector_store = VectorStoreMilvus(
            host="192.168.1.100",  # 虚拟机IP地址
            port="19530",
            collection_name="ai_agent_knowledge"
        )
        print("✅ Milvus 向量存储初始化完成")
    except Exception as e:
        print(f"❌ Milvus 初始化失败: {e}")
        vector_store = None

    # 初始化本地LLM
    try:
        llm = LocalLLMAgent(r"E:\LocalModel\Qwen2-1.5B-Instruct")
        print("✅ 本地LLM初始化完成")
    except Exception as e:
        print(f"❌ LLM初始化失败: {e}")
        print("⚠️ 系统将在没有LLM的情况下启动，仅提供检索功能")
        llm = None

    # 初始化对话记忆
    try:
        memory = ConversationMemory(max_turns=5)
        print("✅ 对话记忆初始化完成")
    except Exception as e:
        print(f"❌ 对话记忆初始化失败: {e}")
        memory = None

    # 初始化企业级代理管理器
    try:
        if llm and vector_store and memory:
            agent_manager = EnterpriseAgentManager(
                llm=llm,
                vector_store=vector_store,
                memory=memory
            )
            print("✅ 企业级代理管理器初始化完成")
        else:
            print("⚠️ 缺少必要组件，企业级代理管理器未初始化")
            agent_manager = None
    except Exception as e:
        print(f"❌ 企业级代理管理器初始化失败: {e}")
        agent_manager = None


@app.route('/')
def home():
    """首页"""
    return render_template('index.html')


@app.route('/ask', methods=['POST'])
def ask():
    """处理用户问题"""
    try:
        data = request.json
        question = data.get('question', '')
        if not question:
            return jsonify({"answer": "请输入问题"})

        # 使用企业级代理管理器处理问题
        try:
            if agent_manager:
                print("✅ 使用企业级代理管理器处理问题")
                response = agent_manager.ask(question)
                print(f"代理管理器返回: {response}")
            else:
                # 降级处理：直接使用vector_store和llm
                print("⚠️ 企业级代理管理器未初始化，使用降级处理")
                # 重新初始化vector_store以确保连接正常
                vector_store = VectorStoreMilvus(
                    host="192.168.1.50",
                    port="19530",
                    collection_name="ai_agent_knowledge"
                )
                print("✅ 重新初始化VectorStore成功")
                
                results = vector_store.advanced_search(question)
                print(f"搜索结果: {results}")

                # 生成回答
                if llm:
                    prompt = f"基于以下信息回答问题：{results} \n问题：{question}"
                    inputs = llm.tokenizer(prompt, return_tensors="pt").to(llm.device)
                    outputs = llm.model.generate(
                        **inputs,
                        max_new_tokens=200,
                        temperature=0.7,
                        top_p=0.95,
                        eos_token_id=llm.tokenizer.eos_token_id
                    )
                    response = llm.tokenizer.decode(outputs[0], skip_special_tokens=True)
                else:
                    response = "LLM未初始化"

        except Exception as e:
            print(f"❌ 处理问题失败: {e}")
            response = "处理问题失败: " + str(e)

        return jsonify({"answer": response})
    except Exception as e:
        print(f"❌ 处理请求失败: {e}")
        return jsonify({"answer": f"处理请求失败: {str(e)}"})


@app.route('/add_text', methods=['POST'])
def add_text():
    """添加文本到Milvus"""
    try:
        data = request.json
        texts = data.get('texts', [])
        if not texts:
            return jsonify({"status": "error", "message": "请提供文本"})

        if vector_store:
            vector_store.add_texts(texts)
            return jsonify({"status": "success", "message": f"成功添加 {len(texts)} 条文本"})
        else:
            return jsonify({"status": "error", "message": "Milvus未初始化"})
    except Exception as e:
        print(f"❌ 添加文本失败: {e}")
        return jsonify({"status": "error", "message": f"添加文本失败: {str(e)}"})


@app.route('/get_stats', methods=['GET'])
def get_stats():
    """获取Milvus集合统计信息"""
    try:
        if vector_store:
            stats = vector_store.get_stats()
            return jsonify({"status": "success", "stats": stats})
        else:
            return jsonify({"status": "error", "message": "Milvus未初始化"})
    except Exception as e:
        print(f"❌ 获取统计信息失败: {e}")
        return jsonify({"status": "error", "message": f"获取统计信息失败: {str(e)}"})


@app.route('/upload_documents', methods=['POST'])
def upload_documents():
    """上传并解析文档到Milvus"""
    try:
        # 检查是否有文件上传
        if 'files' not in request.files:
            return jsonify({"status": "error", "message": "请选择要上传的文件"})
        
        files = request.files.getlist('files')
        if len(files) == 0:
            return jsonify({"status": "error", "message": "请选择要上传的文件"})
        
        # 重新初始化vector_store以确保连接正常
        vector_store = VectorStoreMilvus(
            host="192.168.1.50",
            port="19530",
            collection_name="ai_agent_knowledge"
        )
        print("✅ 重新初始化VectorStore成功")
        
        # 解析文件并添加到Milvus
        total_inserted = 0
        for file in files:
            if file.filename == '':
                continue
            
            try:
                # 读取文件内容
                file_content = file.read().decode('utf-8')
                print(f"📄 解析文件: {file.filename}")
                
                # 分割文本为合理的chunk
                chunks = []
                lines = file_content.split('\n')
                current_chunk = []
                current_length = 0
                max_chunk_length = 500
                
                for line in lines:
                    if current_length + len(line) < max_chunk_length:
                        current_chunk.append(line)
                        current_length += len(line)
                    else:
                        if current_chunk:
                            chunks.append('\n'.join(current_chunk))
                        current_chunk = [line]
                        current_length = len(line)
                
                if current_chunk:
                    chunks.append('\n'.join(current_chunk))
                
                print(f"🔄 将文件分割为 {len(chunks)} 个chunk")
                
                # 添加到Milvus
                if chunks:
                    vector_store.add_texts(chunks)
                    total_inserted += len(chunks)
                    print(f"✅ 成功添加文件 {file.filename} 的 {len(chunks)} 个chunk")
                
            except Exception as e:
                print(f"❌ 处理文件 {file.filename} 失败: {e}")
                continue
        
        if total_inserted > 0:
            return jsonify({"status": "success", "message": f"成功上传并解析 {len(files)} 个文件，添加了 {total_inserted} 个文本chunk到Milvus"})
        else:
            return jsonify({"status": "error", "message": "没有成功添加任何文本到Milvus"})
            
    except Exception as e:
        print(f"❌ 上传文档失败: {e}")
        return jsonify({"status": "error", "message": f"上传文档失败: {str(e)}"})


if __name__ == "__main__":
    # 初始化服务
    init_services()
    # 启动Flask应用
    print("🚀 Flask 服务启动中...")
    app.run(host='0.0.0.0', port=8000, debug=False)