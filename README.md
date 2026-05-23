# 多轮对话聊天机器人 / Multi-turn Chatbot

[中文](#-中文) | [English](#-english)

---

## 🇨🇳 中文

### 项目简介

一个基于 OpenAI 兼容 API 的多轮对话聊天机器人项目，面向**B 站课程教学演示**。通过递进式的 4 个 Python 脚本，从基础概念到工具调用，完整展示大语言模型对话系统的核心原理。

### 架构图

```
用户输入 ──► ConversationManager ──► chat_completion_stream ──► LLM API
                    │                          │
              历史摘要/截断              工具调用(可选)
                    │                          │
              保留最近 keep_num 条       执行 get_weather /
              旧记录生成摘要             get_current_time / set_alarm
```

### 文件说明

| 文件 | 对应课程 | 内容 |
|------|---------|------|
| `01-main.py` | 第1集：环境搭建 + 基础对话 | OpenAI 客户端配置、非流式/流式输出切换、Token 统计 |
| `02-multiRoundsConversation.py` | 第2集：上下文管理 | `ConversationManager` 类、对话历史摘要截断、OOP 封装 |
| `03-functionCalling.py` | 第3集：函数调用概念 | `tools` API 定义、工具映射字典、天气/时间/定时器 |
| `04-tools.py` | 第4集：工具调用实战 | 完整版：对话管理 + 工具调用 + 流式输出整合 |

### 快速开始

**步骤 1：安装依赖**

```bash
pip install openai tiktoken python-dotenv
```

**步骤 2：配置环境变量**

复制模板并填写你的 API 信息：

```bash
cp .env.example .env
```

`.env` 文件内容：

```
BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
API_KEY=your_api_key_here
MODEL_NAME=qwen3.6-plus
```

**步骤 3：运行示例**

```bash
python 01-main.py
python 02-multiRoundsConversation.py
python 03-functionCalling.py
python 04-tools.py
```

### 技术栈

- **Python 3.x** — 脚本语言
- **openai SDK** — OpenAI 兼容 API 调用
- **tiktoken** — Token 计数（cl100k_base 编码）
- **python-dotenv** — 环境变量管理

### 核心功能

- **流式 / 非流式输出** — 通过 `stream=True/False` 一键切换，打字机效果 vs 完整返回
- **上下文窗口管理** — 对话历史超过 `max_num` 条时，自动对旧记录生成摘要，保留最近 `keep_num` 条
- **工具调用（Function Call）** — 模型自动判断是否需要调用外部工具（天气查询、当前时间、定时器）
- **Token 统计** — 实时显示输入/输出/总计 Token 数量

### 学习路线

```
01 基础对话
    │
    ├─► 角色概念（system / user / assistant）
    ├─► 流式 vs 非流式
    └─► Token 统计
        │
        ▼
02 多轮对话管理
    │
    ├─► ConversationManager 类
    ├─► deque 限制历史长度
    └─► 摘要截断策略
        │
        ▼
03 函数调用概念
    │
    ├─► tools 定义（JSON 格式）
    ├─► 工具映射字典
    └─► 工具执行流程
        │
        ▼
04 工具调用实战
    │
    ├─► 完整版整合
    ├─► 天气查询 / 当前时间 / 定时器
    └─► 流式输出最终回复
```

---

## 🇬🇧 English

### Project Overview

A multi-turn dialogue chatbot project based on OpenAI-compatible API, designed for **Bilibili course teaching demonstrations**. Through 4 progressive Python scripts, it demonstrates the core principles of LLM dialogue systems from basic concepts to tool calling.

### Architecture Diagram

```
User Input ──► ConversationManager ──► chat_completion_stream ──► LLM API
                     │                          │
               History Summary/Truncation   Tool Call (optional)
                     │                          │
               Keep recent keep_num items   Execute get_weather /
               Summarize old records        get_current_time / set_alarm
```

### File Structure

| File | Corresponding Course | Content |
|------|---------------------|---------|
| `01-main.py` | Ep 1: Setup + Basic Chat | OpenAI client config, streaming/non-streaming toggle, token counting |
| `02-multiRoundsConversation.py` | Ep 2: Context Management | `ConversationManager` class, history summary truncation, OOP |
| `03-functionCalling.py` | Ep 3: Function Calling Concepts | `tools` API definition, function mapping, weather/time/alarm |
| `04-tools.py` | Ep 4: Tool Calling Practice | Full integration: conversation management + tool calling + streaming |

### Quick Start

**Step 1: Install Dependencies**

```bash
pip install openai tiktoken python-dotenv
```

**Step 2: Configure Environment Variables**

Copy the template and fill in your API credentials:

```bash
cp .env.example .env
```

`.env` file content:

```
BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
API_KEY=your_api_key_here
MODEL_NAME=qwen3.6-plus
```

**Step 3: Run Examples**

```bash
python 01-main.py
python 02-multiRoundsConversation.py
python 03-functionCalling.py
python 04-tools.py
```

### Tech Stack

- **Python 3.x** — Scripting language
- **openai SDK** — OpenAI-compatible API calls
- **tiktoken** — Token counting (cl100k_base encoding)
- **python-dotenv** — Environment variable management

### Core Features

- **Streaming / Non-streaming Output** — Toggle via `stream=True/False`, typewriter effect vs full response
- **Context Window Management** — Auto-summarize old history when exceeding `max_num` messages, keep recent `keep_num` items
- **Tool Calling (Function Call)** — Model automatically decides whether to call external tools (weather, time, timer)
- **Token Statistics** — Real-time display of input/output/total token counts

### Learning Path

```
01 Basic Chat
    │
    ├─► Role Concepts (system / user / assistant)
    ├─► Streaming vs Non-streaming
    └─► Token Counting
        │
        ▼
02 Multi-turn Management
    │
    ├─► ConversationManager Class
    ├─► deque for History Length Limiting
    └─► Summary Truncation Strategy
        │
        ▼
03 Function Calling Concepts
    │
    ├─► Tool Definitions (JSON Format)
    ├─► Function Mapping Dictionary
    └─► Tool Execution Flow
        │
        ▼
04 Tool Calling Practice
    │
    ├─► Full Integration
    ├─► Weather / Time / Timer
    └─► Streaming Final Response
```

## License

MIT
