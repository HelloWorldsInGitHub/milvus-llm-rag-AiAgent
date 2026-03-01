import os
import time
import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig  # 导入量化配置
)


class LocalLLMAgent:
    """
    ⭐ 企业稳定版 本地LLM调用器（Qwen2适配版）
    支持：
    - Qwen2模型专用适配
    - 本地模型路径安全加载
    - GPU/CPU 自动dtype切换
    - 4bit量化解决OOM问题
    - OOM保护
    - 调试日志
    - 推理耗时统计
    - 离线模式加载
    """

    def __init__(self, model_path):
        print("\n🚀 正在初始化本地LLM...")
        print(f"📂 模型路径: {model_path}")

        if not os.path.exists(model_path):
            raise Exception(f"模型路径不存在: {model_path}")

        # ===== 设备检测 =====
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🖥 使用设备: {self.device}")

        # ===== dtype 自动选择 =====
        if self.device == "cuda":
            self.dtype = torch.float16
            # 配置4bit量化（解决显存不足问题）
            self.quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.dtype
            )
        else:
            self.dtype = torch.float32
            self.quantization_config = None

        print(f"🧮 使用dtype: {self.dtype}")

        # ===== 加载Tokenizer（Qwen2专用适配）=====
        print("📥 正在加载Tokenizer...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,  # Qwen2必须设置
                local_files_only=True,    # 离线模式
                padding_side="right",     # 优化生成效果
                use_fast=False            # Qwen2建议关闭fast tokenizer
            )
            # Qwen2专用配置：设置pad_token（如果未设置）
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        except Exception as e:
            print(f"⚠️ Tokenizer加载失败，尝试备选方案: {e}")
            # 备选方案：手动导入Qwen2Tokenizer
            try:
                from qwen_tokenizer import Qwen2Tokenizer
                self.tokenizer = Qwen2Tokenizer.from_pretrained(
                    model_path,
                    local_files_only=True
                )
            except Exception as e2:
                raise Exception(f"Tokenizer加载失败: {e2}")

        # ===== 加载Model（Qwen2专用适配）=====
        print("📥 正在加载Model...")
        try:
            model_kwargs = {
                "torch_dtype": self.dtype,
                "trust_remote_code": True,  # Qwen2必须设置
                "local_files_only": True,   # 离线模式
                "low_cpu_mem_usage": True   # 减少CPU内存占用
            }

            # GPU环境添加量化和自动设备映射
            if self.device == "cuda":
                model_kwargs["device_map"] = "auto"
                model_kwargs["quantization_config"] = self.quantization_config

            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                **model_kwargs
            )

            # CPU环境手动指定设备
            if self.device == "cpu":
                self.model = self.model.to("cpu")

            self.model.eval()
            print("✅ 本地模型加载完成！")

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise Exception("GPU显存不足，请关闭其他程序或使用4bit量化（已默认开启）")
            elif "Qwen2Tokenizer" in str(e):
                raise Exception("Qwen2模型加载失败，请确保Transformers版本≥4.37.0")
            else:
                raise e

    # =========================
    # ⭐ 主推理入口（适配Qwen2 Chat格式）
    # =========================
    def ask(self, messages, max_new_tokens=256):
        print("\n🧠 LocalLLMAgent.ask 开始推理")

        if not messages:
            raise Exception("messages为空")

        # ===== 构建Qwen2标准Chat Prompt =====
        # 适配Qwen2的官方Chat格式，提升生成效果
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except:
            # 备选Prompt格式（兼容旧版本）
            print("⚠️ 使用兼容模式构建Prompt")
            prompt = ""
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                prompt += f"<|{role}|>: {content}\n"
            prompt += "<|assistant|>: "

        print("📏 Prompt长度:", len(prompt))

        # ===== Tokenize =====
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048  # 限制最大输入长度
        ).to(self.model.device)

        input_token_len = inputs.input_ids.shape[-1]
        print("🔢 输入Token数:", input_token_len)

        # ===== 推理（增加OOM保护）=====
        try:
            start = time.time()

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.05,  # 减少重复生成
                    num_return_sequences=1
                )

            cost = time.time() - start
            print(f"⏱ 推理耗时: {round(cost, 2)} 秒")

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("💥 GPU OOM，尝试清理缓存")
                torch.cuda.empty_cache()
                raise Exception("GPU显存不足，建议减小max_new_tokens或使用CPU模式")
            raise e

        # ===== 解码 =====
        new_tokens = outputs[0][input_token_len:]
        response = self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        ).strip()

        print("📏 输出长度:", len(response))
        print(f"🤖 模型回复: {response[:100]}..." if len(response) > 100 else f"🤖 模型回复: {response}")

        return response

    # =========================
    # ⭐ 辅助方法：清理显存
    # =========================
    def cleanup(self):
        if self.device == "cuda":
            torch.cuda.empty_cache()
            print("🧹 已清理GPU缓存")

    # =========================
    # ⭐ 测试方法
    # =========================
    def test(self):
        """快速测试模型是否正常工作"""
        test_messages = [
            {"role": "user", "content": "你好，请介绍一下自己"}
        ]
        try:
            response = self.ask(test_messages, max_new_tokens=100)
            print("\n✅ 模型测试成功！")
            return True
        except Exception as e:
            print(f"\n❌ 模型测试失败: {e}")
            return False


# =========================
# ⭐ 测试代码
# =========================
if __name__ == "__main__":
    # 使用示例
    model_path = r"E:\LocalModel\Qwen2-1.5B-Instruct"
    try:
        llm = LocalLLMAgent(model_path)
        llm.test()
        llm.cleanup()
    except Exception as e:
        print(f"❌ 初始化失败: {e}")