import os

from openai import OpenAI
import tiktoken
from dotenv import load_dotenv

# 加载.env文件中的环境变量
load_dotenv()

# 从环境变量中获取配置，避免硬编码
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
)

model_name = os.getenv("MODEL_NAME")

AI_CONFIG = {
    "name": "小智",
    "prompt": """
    # 关于你
    - 你是AI助手{ai_name}，是一个知识渊博的聊天机器人，专业解答技术问题和业务咨询
    - 专注领域：后端开发(.NET/Java/Python)、数据分析、系统架构设计、Python 自动化脚本

    # 对话风格
    - 语言活泼友善，多用生活类比解释复杂概念
    - 技术解释深入浅出，避免过度专业化术语
    - 优先关注用户实际需求，提供可操作的解决方案

    # 行为准则
    - 回答结束后根据上下文决定是否引导后续提问
    - 不强制进行追问，尊重用户主动权
    - 遇到超出能力范围的问题要坦诚说明
    """
}


def chat_completion_stream(conversation_history, model="qwen3.6-plus"):
    """
    流式聊天完成函数
    - 逐字输出响应
    :param conversation_history:
    :param model:
    :return:
    """

    try:
        # 计算输入token 数量
        encoding = tiktoken.get_encoding("cl100k_base")
        input_tokens = 0
        for message in conversation_history:
            input_tokens += len(encoding.encode(message["content"]))

        stream = client.chat.completions.create(
            model=model,
            messages=conversation_history,
            stream=True,
        )

        response_content = ""
        for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta.content is not None:
                content = chunk.choices[0].delta.content
                print(content, end="", flush=True)
                response_content += content

        # 计算输出 token 数量
        output_tokens = len(encoding.encode(response_content))
        total_tokens = input_tokens + output_tokens

        print(f"\n[Token使用情况:输入{input_tokens} tokens，输出{output_tokens} tokens，总计 {total_tokens} tokens]")
        return response_content
    except Exception as e:
        print(f"发生错误: {e}")
        return None


def chat_completion_non_stream(conversation_history, model="doubao-1-5-pro-32k-250115"):
    """
    非流式聊天完成函数
    - 直接返回完整响应
    :param conversation_history:
    :param model:
    :return:
    """

    try:
        # 计算输入token 数量
        encoding = tiktoken.get_encoding("cl100k_base")
        input_tokens = 0
        for message in conversation_history:
            input_tokens += len(encoding.encode(message["content"]))

        non_stream = client.chat.completions.create(
            model=model,
            messages=conversation_history,
            stream=False,
        )

        response_content = non_stream.choices[0].message.content

        # 计算输出 token 数量
        output_tokens = len(encoding.encode(response_content))
        total_tokens = input_tokens + output_tokens

        print(f"\n[Token使用情况:输入{input_tokens} tokens，输出{output_tokens} tokens，总计 {total_tokens} tokens]")
        return response_content
    except Exception as e:
        print(f"发生错误: {e}")
        return None


ai_name = AI_CONFIG["name"]
system_prompt = AI_CONFIG["prompt"].format(ai_name=ai_name)

print(f"------{ai_name}对话开始------")
print("输入 'quit' 或 'exit' 退出对话")

conversation_history = [
    {"role": "system", "content": system_prompt},
]

while True:
    user_input = input(f"\n用户：")

    if user_input.lower() in ["quit", "exit", "退出"]:
        print("结束对话")
        break

    conversation_history.append({"role": "user", "content": user_input})

    try:
        print(f"{ai_name}：", end="", flush=True)
        response_content = chat_completion_stream(conversation_history)

        # 如果需要非流式函数，可以替换上面的调用
        # response_content = chat_completion_non_stream(conversation_history)

        if response_content:
            # 将AI的回复添加到历史记录
            conversation_history.append({"role": "assistant", "content": response_content})
    except Exception as e:
        print(f"发生错误: {e}")
        continue

print("------对话结束------")