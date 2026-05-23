import json
import os
import datetime
import threading
import time

from openai import OpenAI
import tiktoken
from dotenv import load_dotenv
from collections import deque

load_dotenv()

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


class ConversationManager:
    def __init__(self, system_prompt, keep_num=5, max_num=10):
        """
        初始化对话管理器
        :param system_prompt: 系统提示词
        :param keep_num: 保留最近的聊天记录数
        :param max_num: 最大聊天记录数
        """
        self.system_prompt = system_prompt
        self.keep_num = keep_num
        self.max_num = max_num
        # 使用 deque 来管理对话历史，限制最大长度
        self.conversation_history = deque(maxlen=max_num)
        # 添加系统提示作为初始信息
        self.conversation_history.append({"role": "system", "content": system_prompt})

    def add_message(self, role, content):
        """
        添加消息到对话历史
        :param role: 消息角色
        :param content: 消息内容
        """
        message = {"role": role, "content": content}
        self.conversation_history.append(message)
        return list(self.conversation_history)

    def get_conversation_history(self):
        """
        获取对话历史
        :return: 对话历史列表
        """
        return list(self.conversation_history)

    def summary_context_history(self, model_name="doubao-1-5-pro-32k-250115"):
        """
        当对话历史超过max_num时，对旧历史进行摘要，保留最近keep_num条
        :param model_name: 使用的模型名
        :return: 处理后的对话历史
        """
        # 边界条件检查：无需摘要的情况，直接返回原历史
        if len(self.conversation_history) < self.max_num or self.keep_num >= self.max_num:
            return self.get_conversation_history()

        # 历史分割：拆分为「要保留的新历史」和「要摘要的旧历史」
        history_list = list(self.conversation_history)
        keep_history = history_list[-self.keep_num:]  # 保留最近keep_num条
        actual_conversation = history_list[1:]  # 排除系统提示词的实际对话
        summary_history = []
        # 确保有需要摘要的旧消息，再进行分割
        if len(actual_conversation) > self.keep_num:
            summary_history.extend(actual_conversation[:-self.keep_num])

        # 给模型加摘要指令：最大程度保留用户的关键信息、需求、提问
        summary_history.append({"role": "system", "content": """
            你需要总结以下聊天记录的核心内容，用于后续的对话参考。
            要求：最大程度保留用户的相关信息、需求、提问，不限字数。
        """})

        # 调用非流式函数生成摘要，无需实时，只求完整
        summary_response_content = chat_completion_non_stream(summary_history, model_name)
        if not summary_response_content:
            # 异常处理：生成摘要失败时的兜底提示
            summary_response_content = "之前的对话摘要：因技术原因未生成具体内容，可参考历史对话。"
        print(f"【历史对话摘要】：{summary_response_content}")

        # 更新对话历史：系统提示词 + 摘要 + 最近keep_num条记录
        self.update_context_history(keep_history, summary_response_content)
        return self.get_conversation_history()

    def update_context_history(self, keep_history, summary_response_content):
        """将摘要和最新记录重新组合，更新对话历史"""
        # 清空原有历史，重新构建
        self.conversation_history.clear()
        # 第一步：添加系统提示词，保留AI基础人设
        self.add_message("system", self.system_prompt)
        # 第二步：添加旧历史的摘要，作为模型的"近期记忆"
        self.add_message("system", f"""
            以下是之前的聊天记录摘要，回答时可参考：{summary_response_content}
        """)
        # 第三步：添加最近保留的对话记录，保证最新交流的连贯性
        self.conversation_history.extend(keep_history)

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如：武汉、上海、北京"
                    }
                },
                "required": ["city"]
            },
            "strict": False
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前的系统时间，包括年月日时分秒和星期",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "set_alarm",
            "description": "设置定时器/闹钟，时间单位为秒",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration_seconds": {
                        "type": "number",
                        "description": "定时器持续时间，必须为数字，单位秒"
                    },
                    "reminder_message": {
                        "type": "string",
                        "description": "定时器的提醒消息，默认值为：时间到了！"
                    }
                },
                "required": ["duration_seconds"]
            }
        }
    }
]

def get_city():
    """兜底：默认获取武汉的天气"""
    return "武汉"

def get_weather(city=None):
    """获取指定城市的天气信息"""
    if city is None or city.strip() == "":
        city = get_city()
    return f"{city}当前天气：温度25°C, 晴, 湿度45%, 风力3级"

def get_current_time():
    """获取当前系统时间"""
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime("%Y-%m-%d %H:%M:%S")
    day_of_week = current_time.strftime("%A")
    return f"当前时间：{formatted_time} ({day_of_week})"

def set_alarm(duration_seconds, reminder_message="时间到了！"):
    """设置定时器，用守护线程实现，不阻塞主程序"""
    def timer_thread():
        time.sleep(duration_seconds)
        print(f"\n 定时器提醒: {reminder_message}")
    # 创建守护线程，程序退出时线程自动结束
    thread = threading.Thread(target=timer_thread)
    thread.daemon = True
    thread.start()
    return f"已设置 {duration_seconds} 秒后的定时器，提醒内容: '{reminder_message}'"


# 函数映射字典
function_map = {
    "get_weather": get_weather,
    "get_current_time": get_current_time,
    "set_alarm": set_alarm
}



def handle_tool_call(tool_call):
    """处理模型的工具调用请求，执行对应的Python函数"""
    function_name = tool_call.function.name  # 获取模型指定的函数名
    arguments = json.loads(tool_call.function.arguments)  # 解析参数（JSON→字典）
    print(f"【调用工具】：{function_name}，参数：{arguments}")

    # 执行函数：判断函数名是否在映射表中，避免调用未知函数
    if function_name in function_map:
        try:
            result = function_map[function_name](**arguments)  # 解包参数执行
            print(f"【工具执行成功】：{result}")
            return result
        except Exception as e:
            error_msg = f"工具执行出错：{str(e)}"
            print(error_msg)
            return error_msg
    else:
        error_msg = f"未知工具：{function_name}"
        print(error_msg)
        return error_msg


def chat_completion_stream(conversation_history, model):
    """
    流式聊天完成函数（带工具调用）
    - 模型自动判断是否调用工具
    - 需要调用工具时，执行后流式返回最终结果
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

        # 第一次调用API，携带工具定义，让模型自动选择
        response = client.chat.completions.create(
            model=model,
            messages=conversation_history,
            tools=tools,         # 传入定义的工具列表
            tool_choice="auto",  # 让模型自动选择是否调用工具
            stream=False,
        )

        choice = response.choices[0]

        # 检查模型是否需要调用工具
        if hasattr(choice.message, "tool_calls") and choice.message.tool_calls:
            # 遍历所有工具调用请求（可能多个）
            for tool_call in choice.message.tool_calls:
                function_result = handle_tool_call(tool_call)
                # 将工具执行结果以「tool角色」添加到对话历史
                conversation_history.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.function.name,
                    "content": function_result
                })

            # 再次调用API，让模型基于工具结果生成最终回复（流式）
            stream = client.chat.completions.create(
                model=model,
                messages=conversation_history,
                stream=True,
            )
            # 流式输出结果，打字机效果
            response_content = ""
            for chunk in stream:
                if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    print(content, end="", flush=True)
                    response_content += content

            # 统计模型输出内容的Token数量，并计算总计
            output_tokens = len(encoding.encode(response_content))
            total_tokens = input_tokens + output_tokens
            print(f"\n[Token使用情况: 输入 {input_tokens} tokens, 输出 {output_tokens} tokens, 总计 {total_tokens} tokens]")
            return response_content
        else:
            # 无需调用工具，直接返回内容
            return choice.message.content
    except Exception as e:
        print(f"错误: {e}")
        return None


def chat_completion_non_stream(conversation_history, model):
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
        input_tokens = sum(len(encoding.encode(msg["content"])) for msg in conversation_history)

        response = client.chat.completions.create(
            model=model,
            messages=conversation_history,
            stream=False,
        )

        response_content = response.choices[0].message.content
        # 统计模型输出内容的Token数量，并计算总计
        output_tokens = len(encoding.encode(response_content))
        total_tokens = input_tokens + output_tokens
        print(f"\n[Token使用情况: 输入 {input_tokens} tokens, 输出 {output_tokens} tokens, 总计 {total_tokens} tokens]")
        return response_content
    except Exception as e:
        print(f"错误: {e}")
        return None


ai_name = AI_CONFIG["name"]
system_prompt = AI_CONFIG["prompt"].format(ai_name=ai_name)

# 创建对话管理器实例
chat_manager = ConversationManager(system_prompt, keep_num=5, max_num=10)

print(f"------{ai_name}对话开始------")
print("输入 'quit' 或 'exit' 退出对话")

while True:
    user_input = input("\n用户 > ")

    if user_input.lower() in ["quit", "exit", "退出"]:
        print(f"👋 {ai_name}：感谢使用，再见！")
        break

    try:
        # 在每次请求AI之前，先对历史消息进行总结
        chat_manager.add_message("user", user_input)
        chat_manager.summary_context_history()
        current_conversation = chat_manager.get_conversation_history()

        # 这里可以选择使用流式或者非流式函数
        print(f"{ai_name} > ", end="", flush=True)
        response_content = chat_completion_stream(current_conversation)

        if response_content:
            # 将AI的回复添加到历史记录
            chat_manager.add_message("assistant", response_content)
            print()
        else:
            print("抱歉，我没有理解您的意思，请重新表述。")
    except Exception as e:
        print(f"发生错误: {e}")
        continue

print("🔚 对话结束")

