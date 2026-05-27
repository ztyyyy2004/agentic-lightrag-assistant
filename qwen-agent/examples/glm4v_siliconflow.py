"""
GLM-4.6V via 硅基流动 (SiliconFlow) — Qwen-Agent 示例

运行方式:
    cd qwen-agent
    source .venv/bin/activate
    export SILICONFLOW_API_KEY=<your-key>   # 或直接用项目根目录的 .env 文件
    python examples/glm4v_siliconflow.py
"""

import os

from dotenv import load_dotenv

from qwen_agent.agents import Assistant
from qwen_agent.utils.output_beautify import typewriter_print

# 加载 .env 文件（如果存在）
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))


def init_agent_service():
    api_key = os.getenv('SILICONFLOW_API_KEY')
    if not api_key:
        raise EnvironmentError(
            '未找到 SILICONFLOW_API_KEY 环境变量。\n'
            '请在项目根目录创建 .env 文件，或执行:\n'
            '  export SILICONFLOW_API_KEY=<your-key>'
        )

    llm_cfg = {
        # 硅基流动 OpenAI 兼容接口
        'model': 'zai-org/GLM-4.6V',
        'model_type': 'qwenvl_oai',
        'model_server': 'https://api.siliconflow.cn/v1',
        'api_key': api_key,
        'generate_cfg': {
            'max_input_tokens': 28000,
        },
    }

    bot = Assistant(
        llm=llm_cfg,
        name='GLM-4.6V 助手',
        description='基于硅基流动 GLM-4.6V 的多模态助手',
        system_message='你是一个有用的 AI 助手，擅长理解图片和文字，用中文简洁地回答问题。',
    )
    return bot


def test_text():
    """纯文本对话测试"""
    bot = init_agent_service()
    messages = [{'role': 'user', 'content': '你好！请简单介绍一下你自己。'}]
    print('=== 文本对话测试 ===')
    response_plain_text = ''
    for response in bot.run(messages=messages):
        response_plain_text = typewriter_print(response, response_plain_text)
    print()


def test_image():
    """图片理解测试"""
    bot = init_agent_service()
    pic_url = 'https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/zh-CN/20241022/emyrja/dog_and_girl.jpeg'
    messages = [{
        'role': 'user',
        'content': [
            {'image': pic_url},
            {'text': '请描述一下这张图片里有什么？'}
        ]
    }]
    print('=== 图片理解测试 ===')
    response_plain_text = ''
    for response in bot.run(messages=messages):
        response_plain_text = typewriter_print(response, response_plain_text)
    print()


def app_tui():
    """命令行交互式对话"""
    bot = init_agent_service()
    print('=== GLM-4.6V 交互模式（输入 exit 退出）===')
    messages = []
    while True:
        query = input('\nuser: ').strip()
        if not query:
            continue
        if query.lower() in ('exit', 'quit', 'q'):
            break

        image_url = input('图片 URL（没有直接回车）: ').strip()
        if image_url:
            messages.append({
                'role': 'user',
                'content': [{'image': image_url}, {'text': query}]
            })
        else:
            messages.append({'role': 'user', 'content': query})

        response = []
        response_plain_text = ''
        print('assistant: ', end='', flush=True)
        for response in bot.run(messages=messages):
            response_plain_text = typewriter_print(response, response_plain_text)
        messages.extend(response)
    print('再见！')


if __name__ == '__main__':
    app_tui()

