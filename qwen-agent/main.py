"""
Kimi-K2.5 Web Demo — FastAPI + SSE 流式输出

运行:
    source .venv/bin/activate
    python examples/main.py
    # 浏览器打开 http://localhost:8000
"""

import asyncio
import copy
import json
import logging
import logging.handlers
import os
import threading
import traceback
from typing import Any, Dict, List, Optional

import mimetypes

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from qwen_agent.agents import Assistant
from qwen_agent.tools.read_local_file import ReadLocalFile  # noqa: F401 – triggers tool registration
from qwen_agent.tools.view_lightrag_image import ViewLightragImage  # noqa: F401 – triggers tool registration
from qwen_agent.tools.read_mineru_pdf_page import ReadMineruPdfPage  # noqa: F401 – triggers tool registration
from qwen_agent.tools.bocha_web_search import BochaWebSearch  # noqa: F401 – triggers tool registration

load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

# ---------- 日志配置 ----------
# 日志文件写到项目根目录下的 logs/agent.log，按大小滚动（单文件最大 10 MB，保留 5 个）
_LOG_DIR = os.path.join(os.path.dirname(__file__), 'logs')
os.makedirs(_LOG_DIR, exist_ok=True)
_LOG_FILE = os.path.join(_LOG_DIR, 'agent.log')

_file_handler = logging.handlers.RotatingFileHandler(
    _LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8'
)
_file_handler.setLevel(logging.DEBUG)
_file_handler.setFormatter(logging.Formatter(
    '%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
))

_console_handler = logging.StreamHandler()
_console_handler.setLevel(logging.INFO)
_console_handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))

_root_logger = logging.getLogger()
_root_logger.setLevel(logging.DEBUG)
_root_logger.addHandler(_file_handler)
_root_logger.addHandler(_console_handler)

logger = logging.getLogger('agent')


def _trunc(v, n=300):
    """将任意值转成字符串并截断，方便写进日志。"""
    s = repr(v) if not isinstance(v, str) else v
    return s[:n] + f'…(+{len(s)-n})' if len(s) > n else s


app = FastAPI()

_STATIC_DIR = os.path.join(os.path.dirname(__file__), 'web_static')
app.mount('/static', StaticFiles(directory=_STATIC_DIR), name='static')

# ---------- 全局 agent 单例 ----------

_BASE_DIR = os.path.dirname(__file__)
_MCP_RUNTIME_PATH = os.path.join(_BASE_DIR, 'runtime_mcp_servers.json')
_LIGHTRAG_PROJECT_PATH = os.getenv('LIGHTRAG_PROJECT_PATH', '../lightrag')
_LIGHTRAG_MCP_SERVER_PATH = os.getenv(
    'LIGHTRAG_MCP_SERVER_PATH',
    os.path.join(_LIGHTRAG_PROJECT_PATH, 'lightrag_mcp_server.py'),
)
_LIGHTRAG_BASE_URL = os.getenv('LIGHTRAG_BASE_URL', 'http://localhost:19621')
_LIGHTRAG_API_KEY = os.getenv('LIGHTRAG_API_KEY')

_BUILTIN_MCP_SERVERS: Dict[str, Dict[str, Any]] = {
    'lightrag': {
        'command': 'uv',
        'args': [
            'run',
            '--project', _LIGHTRAG_PROJECT_PATH,
            'python',
            _LIGHTRAG_MCP_SERVER_PATH,
        ],
        'env': {
            'LIGHTRAG_BASE_URL': _LIGHTRAG_BASE_URL,
            **({'LIGHTRAG_API_KEY': _LIGHTRAG_API_KEY} if _LIGHTRAG_API_KEY else {}),
        },
    }
}
_BUILTIN_MCP_READONLY = set(_BUILTIN_MCP_SERVERS.keys())
_AGENT_LOCK = threading.RLock()


def _ensure_runtime_mcp_file():
    if not os.path.exists(_MCP_RUNTIME_PATH):
        with open(_MCP_RUNTIME_PATH, 'w', encoding='utf-8') as f:
            json.dump({'mcpServers': {}}, f, ensure_ascii=False, indent=2)


def _load_user_mcp_servers() -> Dict[str, Dict[str, Any]]:
    _ensure_runtime_mcp_file()
    try:
        with open(_MCP_RUNTIME_PATH, 'r', encoding='utf-8') as f:
            payload = json.load(f)
    except Exception:
        logger.warning('读取 runtime_mcp_servers.json 失败，回退为空配置', exc_info=True)
        return {}
    mcp_servers = payload.get('mcpServers', {})
    if not isinstance(mcp_servers, dict):
        logger.warning('runtime_mcp_servers.json 中 mcpServers 非对象，回退为空配置')
        return {}
    out = {}
    for name, cfg in mcp_servers.items():
        if isinstance(name, str) and isinstance(cfg, dict):
            out[name] = cfg
    return out


def _save_user_mcp_servers(mcp_servers: Dict[str, Dict[str, Any]]):
    with open(_MCP_RUNTIME_PATH, 'w', encoding='utf-8') as f:
        json.dump({'mcpServers': mcp_servers}, f, ensure_ascii=False, indent=2)


def _merge_mcp_servers(user_mcp_servers: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    merged = copy.deepcopy(_BUILTIN_MCP_SERVERS)
    for name, cfg in user_mcp_servers.items():
        if name in _BUILTIN_MCP_READONLY:
            continue
        merged[name] = copy.deepcopy(cfg)
    return merged


def _register_short_aliases(agent: Assistant):
    # Register short-name aliases for MCP tools so the model can call them
    # without the server-name prefix (e.g. "lightrag_retrieve" in addition to
    # "lightrag-lightrag_retrieve").  This prevents "Tool does not exists" errors
    # when the model omits the server prefix in its tool call.
    for _full_name, _tool_obj in list(agent.function_map.items()):
        if '-' in _full_name:
            _short_name = _full_name.split('-', 1)[1]
            if _short_name not in agent.function_map:
                agent.function_map[_short_name] = _tool_obj


def build_agent(mcp_servers: Dict[str, Dict[str, Any]]):
    api_key = os.getenv('SILICONFLOW_API_KEY')
    if not api_key:
        raise EnvironmentError('未设置 SILICONFLOW_API_KEY')
    agent = Assistant(
        llm={
            'model': os.getenv('QWEN_AGENT_MODEL', 'Pro/moonshotai/Kimi-K2.5'),
            'model_type': os.getenv('QWEN_AGENT_MODEL_TYPE', 'qwenvl_oai'),
            'model_server': os.getenv('QWEN_AGENT_MODEL_SERVER', 'https://api.siliconflow.cn/v1'),
            'api_key': api_key,
            'generate_cfg': {'max_input_tokens': 28000},
        },
        name='Kimi-K2.5 助手',
        system_message=(
            '你是一个有用的 AI 助手，擅长理解图片和文字，用中文回答问题。\n\n'
            '你拥有以下工具：\n'
            '1. read_local_file：读取本地文件。图片文件（png/jpg/jpeg/gif/bmp/webp/tiff）会直接展示给你，'
            '文档文件（pdf/docx/pptx/txt/html/csv/tsv/xlsx/xls）会提取文本内容。\n'
            '2. view_lightrag_image：查看 LightRAG 知识库中的图片，只需提供文档名称（doc_name）和图片文件名（image_name），'
            '无需完整路径，系统会自动拼接完整路径。\n'
            '3. read_mineru_pdf_page：读取指定 PDF 某一页的 MinerU 解析结果。输入 pdf_path 和 page，'
            '返回该页文字内容以及该页包含的图片。适用于用户要求阅读 PDF 某一页时，以及需要针对某一文档逐页寻找信息时。\n'
            '4. bocha_web_search：联网搜索工具，从互联网搜索最新的网页信息。'
            '当知识库中没有相关信息、或用户明确要求联网搜索、或问题涉及实时新闻/最新动态时使用。\n'
            '5. lightrag：专业知识库检索工具。知识库数据目录由 LightRAG 服务配置决定。\n\n'
            '## 回答流程（必须严格遵守）\n\n'
            '遇到需要专业知识的问题时，按以下步骤操作：\n'
            '第一步：调用 lightrag 工具检索相关内容，优先使用 mode="mix"。\n'
            '  - 若首次检索结果与问题无关或信息不足，请换用不同的关键词、近义词或从不同角度，'
            '再次调用 lightrag 检索（每次使用不同的 query，最多尝试 3 次），'
            '确认知识库确实无相关信息后再停止。\n'
            '  - 对于复杂的多方面问题，可将问题拆解成若干子问题，针对每个子问题分别调用 lightrag '
            '进行检索，再综合全部检索结果作答。\n'
            '第二步：阅读检索结果，判断其中哪些图片与当前问题相关。'
            '对于 LightRAG 检索结果中提到的图片，使用 view_lightrag_image 工具查看，'
            '只需从检索结果中提取文档名和图片文件名即可（无需拼完整路径）。'
            '确保给用户展示的图片都经过了查看确认。'
            '尽可能以图文并茂的方式进行回答，只对**有助于回答问题**的图片调用工具查看。\n'
            '第三步：综合检索文本与你查看过的图片内容，给出完整准确的回答。\n\n'
            '## 图片嵌入格式（重要）\n\n'
            '在最终回答中，如果你希望向用户展示某张图片，可使用以下两种格式之一：\n'
            '1. 完整路径格式：[[IMG:/绝对/路径/图片.png]]\n'
            '2. LightRAG 简化格式：[[LIMG:文档名/图片文件名]]\n'
            '   例如 [[LIMG:some_doc/figure1.png]]，前端会自动拼接完整路径并渲染。\n'
            '对于知识库图片，优先使用 [[LIMG:...]] 简化格式。'
            '只嵌入你认为对用户理解回答有帮助的图片，不要无意义地嵌入所有图片，条件允许时尽量做到图文并茂。\n\n'
            '其他规则：\n'
            '- 严格基于检索结果和图片内容作答，不得凭空编造或混入工具未提供的内容。\n'
            '- 如果多次检索后结果均为空或与问题无关，明确告知用户知识库中没有找到相关信息。'
            '可根据情况建议用户使用联网搜索，或直接调用 bocha_web_search 进行补充搜索。\n'
            '- 当用户直接提供本地路径时，若是指定读取 PDF 某一页，优先调用 read_mineru_pdf_page；否则直接调用 read_local_file 读取。'
        ),
        function_list=[
            'read_local_file',
            'view_lightrag_image',
            'read_mineru_pdf_page',
            'bocha_web_search',
            {'mcpServers': mcp_servers}
        ],
    )
    _register_short_aliases(agent)
    return agent


def _build_agent_from_runtime() -> Assistant:
    user_mcp = _load_user_mcp_servers()
    merged_mcp = _merge_mcp_servers(user_mcp)
    return build_agent(merged_mcp)


def _rebuild_agent() -> Assistant:
    global AGENT
    with _AGENT_LOCK:
        AGENT = _build_agent_from_runtime()
        return AGENT


def _get_agent() -> Assistant:
    with _AGENT_LOCK:
        return AGENT


AGENT = _build_agent_from_runtime()

# ---------- 图片代理接口 ----------

_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp', '.tiff', '.tif', '.svg'}

@app.get('/image')
async def serve_image(path: str = Query(..., description='本地图片绝对路径')):
    """将本地图片文件安全地返回给浏览器。"""
    import pathlib
    p = pathlib.Path(path)
    if not p.is_absolute():
        raise HTTPException(status_code=400, detail='路径必须是绝对路径')
    if p.suffix.lower() not in _IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail='不支持的文件类型')
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail='图片文件不存在')
    mime = mimetypes.guess_type(str(p))[0] or 'image/png'
    return FileResponse(str(p), media_type=mime)


# ---------- API ----------

class Turn(BaseModel):
    role: str          # "user" | "assistant"
    text: str
    image: Optional[str] = None  # base64 data-url，仅 user 消息可有

class ChatRequest(BaseModel):
    history: List[Turn]


class McpConfigPayload(BaseModel):
    mcpServers: Dict[str, Dict[str, Any]]


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(val) for k, val in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    try:
        json.dumps(v, ensure_ascii=False)
        return v
    except Exception:
        return str(v)


def _safe_tool_meta(tool_obj: Any) -> Dict[str, Any]:
    desc = getattr(tool_obj, 'description', '') or ''
    params = (
        getattr(tool_obj, 'parameters', None)
        or getattr(tool_obj, 'args_schema', None)
        or getattr(tool_obj, 'schema', None)
        or {}
    )
    return {'description': str(desc), 'parameters': _jsonable(params)}


def _collect_mcp_overview(agent: Assistant) -> Dict[str, Any]:
    user_mcp = _load_user_mcp_servers()
    merged = _merge_mcp_servers(user_mcp)

    server_tools: Dict[str, List[Dict[str, Any]]] = {}
    non_mcp_tools: List[Dict[str, Any]] = []
    for tool_name, tool_obj in agent.function_map.items():
        meta = _safe_tool_meta(tool_obj)
        if '-' in tool_name:
            server_name, short_name = tool_name.split('-', 1)
            server_tools.setdefault(server_name, []).append({
                'fullName': tool_name,
                'name': short_name,
                'description': meta['description'],
                'parameters': meta['parameters'],
            })
        else:
            non_mcp_tools.append({
                'name': tool_name,
                'description': meta['description'],
                'parameters': meta['parameters'],
            })

    for tools in server_tools.values():
        tools.sort(key=lambda x: x['name'])
    non_mcp_tools.sort(key=lambda x: x['name'])

    servers = []
    for server_name, cfg in merged.items():
        servers.append({
            'name': server_name,
            'readonly': server_name in _BUILTIN_MCP_READONLY,
            'source': 'builtin' if server_name in _BUILTIN_MCP_READONLY else 'user',
            'config': cfg,
            'tools': server_tools.get(server_name, []),
        })
    servers.sort(key=lambda x: (0 if x['readonly'] else 1, x['name']))

    return {
        'mcpServers': merged,
        'servers': servers,
        'nonMcpTools': non_mcp_tools,
        'readonlyServers': sorted(_BUILTIN_MCP_READONLY),
    }


@app.get('/mcp/config')
async def get_mcp_config():
    agent = _get_agent()
    return _collect_mcp_overview(agent)


@app.post('/mcp/config')
async def upsert_mcp_config(payload: McpConfigPayload):
    incoming = payload.mcpServers
    if not isinstance(incoming, dict):
        raise HTTPException(status_code=400, detail='mcpServers 必须是对象')
    for name, cfg in incoming.items():
        if not isinstance(name, str) or not name.strip():
            raise HTTPException(status_code=400, detail='mcpServers 的 key 必须是非空字符串')
        if name in _BUILTIN_MCP_READONLY:
            raise HTTPException(status_code=400, detail=f'内置服务器 {name} 为只读，不允许覆盖')
        if not isinstance(cfg, dict):
            raise HTTPException(status_code=400, detail=f'服务器 {name} 的配置必须是对象')
        if 'command' not in cfg:
            raise HTTPException(status_code=400, detail=f'服务器 {name} 缺少 command 字段')

    with _AGENT_LOCK:
        current_user_mcp = _load_user_mcp_servers()
        for name, cfg in incoming.items():
            current_user_mcp[name] = cfg
        _save_user_mcp_servers(current_user_mcp)
        _rebuild_agent()
        overview = _collect_mcp_overview(AGENT)
    return {'ok': True, 'message': 'MCP 配置已更新并生效', 'data': overview}


@app.delete('/mcp/config/{server_name}')
async def delete_mcp_config(server_name: str):
    if not server_name or not server_name.strip():
        raise HTTPException(status_code=400, detail='server_name 不能为空')
    server_name = server_name.strip()
    if server_name in _BUILTIN_MCP_READONLY:
        raise HTTPException(status_code=400, detail=f'内置服务器 {server_name} 为只读，不能删除')

    with _AGENT_LOCK:
        current_user_mcp = _load_user_mcp_servers()
        if server_name not in current_user_mcp:
            raise HTTPException(status_code=404, detail=f'服务器 {server_name} 不存在或已被删除')
        del current_user_mcp[server_name]
        _save_user_mcp_servers(current_user_mcp)
        _rebuild_agent()
        overview = _collect_mcp_overview(AGENT)

    return {'ok': True, 'message': 'MCP 配置已删除并生效', 'data': overview}


def build_messages(history: List[Turn]):
    """把前端历史转换为 qwen-agent messages 格式"""
    msgs = []
    for turn in history:
        if turn.role == 'user':
            if turn.image:
                # data-url 格式: "data:image/png;base64,xxxx"
                msgs.append({'role': 'user', 'content': [
                    {'image': turn.image},
                    {'text': turn.text},
                ]})
            else:
                msgs.append({'role': 'user', 'content': turn.text})
        else:
            msgs.append({'role': 'assistant', 'content': turn.text})
    return msgs

@app.post('/chat')
async def chat(req: ChatRequest):
    messages = build_messages(req.history)
    agent = _get_agent()

    async def event_stream():
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def run_agent():
            try:
                import json as _json
                prev_key = ''
                for round_idx, response in enumerate(agent.run(messages=messages)):
                    last_content = ''
                    last_thinking = ''
                    tool_calls = []      # [{name, args, result, status}]
                    pending = []         # 等待结果的 tool call

                    logger.debug('=== round %d ===  msg_count=%d', round_idx, len(response))

                    for msg_idx, msg in enumerate(response):
                        role = msg.get('role', '')
                        content = msg.get('content', '') or ''
                        all_keys = list(msg.keys()) if isinstance(msg, dict) else dir(msg)

                        logger.debug(
                            '[round=%d msg=%d] role=%r  keys=%s  content_type=%s  content_preview=%s',
                            round_idx, msg_idx, role, all_keys,
                            type(content).__name__, _trunc(content)
                        )

                        if role == 'assistant':
                            # 提取文字内容和 function_call
                            if isinstance(content, list):
                                texts = []
                                for item_idx, item in enumerate(content):
                                    t = item.get('text', '') if isinstance(item, dict) else getattr(item, 'text', '')
                                    item_keys = list(item.keys()) if isinstance(item, dict) else [a for a in dir(item) if not a.startswith('_')]
                                    logger.debug(
                                        '  [content[%d]] keys=%s  text=%s',
                                        item_idx, item_keys, _trunc(t or '')
                                    )
                                    if t:
                                        texts.append(t)
                                    fc = item.get('function_call') if isinstance(item, dict) else getattr(item, 'function_call', None)
                                    if fc:
                                        if not isinstance(fc, dict):
                                            fc = fc if hasattr(fc, 'get') else {'name': str(fc), 'arguments': ''}
                                        logger.debug('  [function_call in content] name=%r args=%s',
                                                     fc.get('name', ''), _trunc(fc.get('arguments', '')))
                                        pending.append({'name': fc.get('name', ''), 'args': fc.get('arguments', ''), 'result': None, 'result_image': None, 'status': 'calling'})
                                last_content = ''.join(texts)
                            else:
                                last_content = str(content) if content else ''

                            # 顶层 function_call 字段（FunctionCall pydantic 对象或 dict）
                            top_fc = msg.get('function_call')
                            if top_fc:
                                fn_name = getattr(top_fc, 'name', '') or (top_fc.get('name', '') if isinstance(top_fc, dict) else '')
                                fn_args = getattr(top_fc, 'arguments', '') or (top_fc.get('arguments', '') if isinstance(top_fc, dict) else '')
                                logger.debug('  [top-level function_call] name=%r args=%s', fn_name, _trunc(fn_args))
                                if fn_name:
                                    pending.append({'name': fn_name, 'args': fn_args, 'result': None, 'result_image': None, 'status': 'calling'})

                            rc = msg.get('reasoning_content', '') or ''
                            if isinstance(rc, list):
                                rc = ''.join(
                                    (x.get('text', '') if isinstance(x, dict) else getattr(x, 'text', '') or '')
                                    for x in rc
                                )
                            if rc:
                                logger.debug('  [reasoning_content] %s', _trunc(rc))
                                last_thinking = rc

                        elif role in ('tool', 'function'):
                            # 匹配 pending 调用，填入结果
                            result_text = content
                            result_image = None  # 本地图片路径（通过 /image 接口加载，避免 base64 大包）
                            if isinstance(result_text, list):
                                texts = []
                                for x in result_text:
                                    t = x.get('text', '') if isinstance(x, dict) else getattr(x, 'text', '') or ''
                                    img = x.get('image', '') if isinstance(x, dict) else getattr(x, 'image', '') or ''
                                    if t:
                                        texts.append(t)
                                    if img and not result_image:
                                        result_image = img  # 只存路径，前端通过 /image?path= 加载
                                result_text = ''.join(texts)
                            result_str = str(result_text)[:10000] if result_text else ('[图片]' if result_image else '')
                            tool_name = msg.get('name', '')
                            logger.debug(
                                '  [tool result] name=%r  result_preview=%s  result_image=%r',
                                tool_name, _trunc(result_str), result_image
                            )
                            matched = False
                            for tc in pending:
                                if tc['status'] == 'calling' and (not tool_name or tc['name'] == tool_name):
                                    tc['result'] = result_str
                                    tc['result_image'] = result_image
                                    tc['status'] = 'done'
                                    matched = True
                                    break
                            if not matched:
                                # Phantom self-calls (model tried to invoke a non-existent tool) produce
                                # results like "Tool  does not exists." — these are expected noise, not bugs.
                                is_phantom = 'does not exist' in result_str.lower()
                                log_fn = logger.debug if is_phantom else logger.warning
                                log_fn('  [tool result] 未匹配到 pending tool call，name=%r  pending=%s',
                                       tool_name, [p['name'] for p in pending])
                                pending.append({'name': tool_name, 'args': '', 'result': result_str, 'result_image': result_image, 'status': 'done'})

                        else:
                            logger.debug('  [unknown role=%r] content=%s', role, _trunc(content))

                    tool_calls = pending  # pending 里已经有最终状态

                    answer = last_content.replace('<|begin_of_box|>', '').replace('<|end_of_box|>', '')
                    thinking = last_thinking
                    logger.debug(
                        '--- snapshot round=%d  answer_len=%d  thinking_len=%d  tool_calls=%d ---',
                        round_idx, len(answer), len(thinking), len(tool_calls)
                    )

                    tc_key = _json.dumps(tool_calls, ensure_ascii=False)
                    cur_key = f"{answer}||{thinking}||{tc_key}"

                    if cur_key != prev_key:
                        prev_key = cur_key
                        loop.call_soon_threadsafe(
                            queue.put_nowait,
                            {'type': 'snapshot', 'text': answer, 'thinking': thinking, 'tool_calls': tool_calls}
                        )
                loop.call_soon_threadsafe(queue.put_nowait, {'type': 'done'})
            except Exception as e:
                tb = traceback.format_exc()
                logger.error('[run_agent] exception:\n%s', tb)
                loop.call_soon_threadsafe(queue.put_nowait, {'type': 'error', 'text': str(e)})

        import threading
        threading.Thread(target=run_agent, daemon=True).start()

        while True:
            item = await queue.get()
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            if item['type'] in ('done', 'error'):
                break

    return StreamingResponse(event_stream(), media_type='text/event-stream')

# ---------- 前端页面 ----------

HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kimi-K2.5 Demo</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #f5f5f5;
    height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
  }

  header {
    width: 100%;
    padding: 14px 24px;
    background: #fff;
    border-bottom: 1px solid #e8e8e8;
    font-size: 16px;
    font-weight: 600;
    color: #222;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .header-left {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  header span.dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #4ade80;
    display: inline-block;
  }
  #mcp-toggle-btn {
    position: fixed;
    right: 14px;
    top: 72px;
    z-index: 1200;
    border: none;
    background: #4f46e5;
    color: #fff;
    border-radius: 8px 0 0 8px;
    padding: 8px 10px;
    font-size: 12px;
    cursor: pointer;
    box-shadow: 0 2px 8px rgba(0, 0, 0, .15);
  }
  #mcp-sidebar {
    position: fixed;
    top: 56px;
    right: -380px;
    width: 380px;
    height: calc(100vh - 56px);
    background: #ffffff;
    border-left: 1px solid #e5e7eb;
    box-shadow: -4px 0 18px rgba(0, 0, 0, .08);
    z-index: 1100;
    transition: right .22s ease;
    display: flex;
    flex-direction: column;
  }
  #mcp-sidebar.open { right: 0; }
  .mcp-side-head {
    padding: 12px 14px;
    border-bottom: 1px solid #e5e7eb;
    font-weight: 600;
    color: #111827;
  }
  .mcp-side-body {
    flex: 1;
    overflow-y: auto;
    padding: 10px 12px 14px;
  }
  .mcp-section {
    margin-bottom: 10px;
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    overflow: hidden;
  }
  .mcp-section > summary {
    cursor: pointer;
    padding: 8px 10px;
    font-size: 13px;
    color: #374151;
    background: #f9fafb;
    user-select: none;
  }
  .mcp-section-body {
    padding: 8px 10px;
    font-size: 12px;
    color: #4b5563;
    line-height: 1.55;
    background: #fff;
  }
  .mcp-pill {
    display: inline-block;
    margin-left: 6px;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 11px;
    background: #eef2ff;
    color: #4338ca;
  }
  .mcp-pill.readonly {
    background: #fee2e2;
    color: #991b1b;
  }
  .mcp-server-card {
    border: 1px solid #e5e7eb;
    border-radius: 6px;
    margin-bottom: 8px;
    overflow: hidden;
  }
  .mcp-server-card > summary {
    cursor: pointer;
    padding: 6px 8px;
    background: #f8fafc;
    font-size: 12px;
    color: #1f2937;
  }
  .mcp-server-body { padding: 8px; background: #fff; }
  .mcp-tool-item {
    border: 1px solid #ede9fe;
    border-radius: 6px;
    margin-bottom: 6px;
  }
  .mcp-tool-item > summary {
    cursor: pointer;
    padding: 6px 8px;
    background: #faf5ff;
    font-size: 12px;
    color: #5b21b6;
  }
  .mcp-tool-body { padding: 7px 8px; font-size: 12px; color: #374151; }
  .mcp-json {
    width: 100%;
    min-height: 110px;
    font-family: monospace;
    font-size: 12px;
    border: 1px solid #d1d5db;
    border-radius: 6px;
    padding: 8px;
    resize: vertical;
  }
  .mcp-actions {
    margin-top: 8px;
    display: flex;
    gap: 8px;
    align-items: center;
  }
  #mcp-apply-btn {
    border: none;
    background: #4f46e5;
    color: #fff;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    cursor: pointer;
  }
  .mcp-del-btn {
    border: none;
    background: #ef4444;
    color: #fff;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    cursor: pointer;
  }
  .mcp-del-btn:hover { filter: brightness(0.95); }
  #mcp-msg { font-size: 12px; color: #6b7280; }

  #chat-wrap {
    flex: 1;
    width: 100%;
    max-width: 1100px;
    overflow-y: auto;
    padding: 24px 16px 8px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  .bubble-row {
    display: flex;
    gap: 10px;
  }
  .bubble-row.user { flex-direction: row-reverse; }

  .avatar {
    width: 32px; height: 32px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px;
    flex-shrink: 0;
    font-weight: 600;
  }
  .avatar.user { background: #6366f1; color: #fff; }
  .avatar.bot  { background: #e5e7eb; color: #374151; }

  .bubble {
    max-width: 85%;
    padding: 10px 14px;
    border-radius: 12px;
    line-height: 1.6;
    font-size: 14px;
    word-break: break-word;
  }
  .bubble.user { background: #6366f1; color: #fff; border-bottom-right-radius: 4px; white-space: pre-wrap; }
  .bubble.bot  { background: #fff; color: #222; border-bottom-left-radius: 4px;
                 box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .bubble img.preview {
    display: block;
    max-width: 260px;
    max-height: 200px;
    border-radius: 8px;
    margin-bottom: 6px;
  }

  .thinking {
    color: #9ca3af;
    font-size: 13px;
    font-style: italic;
    animation: blink 1s step-start infinite;
  }
  @keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.3; }
  }

  .think-block {
    margin-bottom: 8px;
    border: 1px solid #e5e7eb;
    border-radius: 6px;
    overflow: hidden;
    font-size: 12px;
    white-space: normal;
  }
  .think-block > summary {
    cursor: pointer;
    padding: 5px 10px;
    color: #9ca3af;
    user-select: none;
    list-style: none;
    display: flex;
    align-items: center;
    gap: 4px;
  }
  .think-block > summary::before { content: '▶'; font-size: 10px; transition: transform .2s; }
  .think-block[open] > summary::before { transform: rotate(90deg); }
  .think-content {
    padding: 8px 10px;
    color: #6b7280;
    white-space: pre-wrap;
    border-top: 1px solid #e5e7eb;
    background: #fafafa;
    line-height: 1.55;
    max-height: 400px;
    overflow-y: auto;
  }
  /* 工具调用子块 */
  .tool-call-item {
    border-top: 1px solid #e5e7eb;
  }
  .tool-call-item summary {
    cursor: pointer;
    padding: 4px 10px 4px 22px;
    color: #6366f1;
    user-select: none;
    list-style: none;
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
  }
  .tool-call-item summary::before { content: '▶'; font-size: 9px; transition: transform .2s; color: #9ca3af; }
  .tool-call-item[open] summary::before { transform: rotate(90deg); }
  .tool-call-item .status-icon { font-size: 11px; }
  .tool-call-body {
    padding: 6px 10px 6px 22px;
    background: #f8f8ff;
    font-family: monospace;
    font-size: 11px;
    color: #374151;
    white-space: pre-wrap;
    word-break: break-all;
    max-height: 500px;
    overflow-y: auto;
    border-top: 1px solid #ede9fe;
  }
  .tool-section-label { font-weight: 600; color: #6b7280; margin-bottom: 2px; }
  .tool-result-text { color: #374151; }
  .tool-result-img {
    display: block;
    max-width: 240px;
    max-height: 180px;
    border-radius: 6px;
    margin-top: 4px;
    border: 1px solid #e5e7eb;
  }

  /* input area */
  #input-area {
    width: 100%;
    max-width: 1100px;
    padding: 12px 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  #paste-hint {
    font-size: 12px;
    color: #9ca3af;
    text-align: center;
  }

  #image-preview-wrap {
    display: none;
    position: relative;
    width: fit-content;
  }
  #image-preview-wrap img {
    max-height: 120px;
    border-radius: 8px;
    border: 1px solid #e5e7eb;
  }
  #clear-img {
    position: absolute; top: -6px; right: -6px;
    width: 20px; height: 20px;
    border-radius: 50%;
    background: #6b7280;
    color: #fff;
    border: none;
    cursor: pointer;
    font-size: 12px;
    display: flex; align-items: center; justify-content: center;
    line-height: 1;
  }

  #row {
    display: flex;
    gap: 8px;
    align-items: flex-end;
  }

  #text-input {
    flex: 1;
    resize: none;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 14px;
    font-family: inherit;
    outline: none;
    line-height: 1.5;
    max-height: 160px;
    background: #fff;
    transition: border-color .15s;
  }
  #text-input:focus { border-color: #6366f1; }

  #send-btn {
    width: 40px; height: 40px;
    border-radius: 10px;
    border: none;
    background: #6366f1;
    color: #fff;
    cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    transition: background .15s, opacity .15s;
    flex-shrink: 0;
  }
  #send-btn:disabled { opacity: .4; cursor: default; }
  #send-btn svg { width: 18px; height: 18px; }

  /* 运行状态指示器 */
  @keyframes spin { to { transform: rotate(360deg); } }
  .spinner {
    width: 13px; height: 13px;
    border: 2px solid #e0e0f0;
    border-top-color: #6366f1;
    border-radius: 50%;
    animation: spin 0.75s linear infinite;
    flex-shrink: 0;
  }
  #gen-status {
    display: none;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    color: #6b7280;
  }
  #gen-timer {
    font-variant-numeric: tabular-nums;
    color: #9ca3af;
  }

  /* 工具调用结果——可展开 */
  .tool-call-body {
    padding: 6px 10px 0 22px;
    background: #f8f8ff;
    font-family: monospace;
    font-size: 11px;
    color: #374151;
    white-space: pre-wrap;
    word-break: break-all;
    border-top: 1px solid #ede9fe;
    position: relative;
    max-height: 180px;
    overflow: hidden;
    transition: max-height 0.2s ease;
  }
  .tool-call-body.expanded {
    max-height: none;
    overflow: visible;
  }
  /* 折叠时底部渐变遮罩 */
  .tool-call-body:not(.expanded).overflows::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 40px;
    background: linear-gradient(transparent, #f8f8ff);
    pointer-events: none;
  }
  .tool-expand-btn {
    display: none;
    width: 100%;
    padding: 4px 0;
    font-size: 11px;
    color: #6366f1;
    background: #f0f0ff;
    border: none;
    border-top: 1px solid #ede9fe;
    cursor: pointer;
    text-align: center;
  }
  .tool-expand-btn:hover { background: #e8e8ff; }
  .tool-call-body.overflows ~ .tool-expand-btn { display: block; }
  /* 内容内边距（原来 padding-bottom 在 body 里，现在移出来） */
  .tool-call-inner { padding-bottom: 6px; }

  /* 大模型回答中内嵌图片 */
  .inline-img-wrap {
    display: block;
    margin: 8px 0;
  }
  .inline-img-wrap img.inline-img {
    display: block;
    max-width: 100%;
    max-height: 420px;
    border-radius: 8px;
    border: 1px solid #e5e7eb;
    cursor: zoom-in;
  }
  .inline-img-error {
    display: inline-block;
    padding: 4px 8px;
    background: #fee2e2;
    color: #b91c1c;
    border-radius: 4px;
    font-size: 12px;
    font-family: monospace;
  }

  /* Markdown 渲染样式 */
  .bubble.bot h1, .bubble.bot h2, .bubble.bot h3,
  .bubble.bot h4, .bubble.bot h5, .bubble.bot h6 {
    margin: 12px 0 6px; line-height: 1.4; font-weight: 600;
  }
  .bubble.bot h1:first-child, .bubble.bot h2:first-child,
  .bubble.bot h3:first-child, .bubble.bot p:first-child { margin-top: 0; }
  .bubble.bot h1 { font-size: 1.35em; }
  .bubble.bot h2 { font-size: 1.2em; }
  .bubble.bot h3 { font-size: 1.08em; }
  .bubble.bot p { margin: 6px 0; }
  .bubble.bot p:last-child { margin-bottom: 0; }
  .bubble.bot ul, .bubble.bot ol { margin: 6px 0; padding-left: 1.5em; }
  .bubble.bot li { margin: 2px 0; }
  .bubble.bot li > p { margin: 2px 0; }
  .bubble.bot blockquote {
    margin: 6px 0; padding: 4px 12px;
    border-left: 3px solid #d1d5db; color: #6b7280;
    background: #f9fafb; border-radius: 0 4px 4px 0;
  }
  .bubble.bot code {
    background: #f3f4f6; padding: 1px 5px; border-radius: 4px;
    font-size: 0.88em;
    font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
  }
  .bubble.bot pre {
    margin: 8px 0; padding: 10px 12px;
    background: #1e1e2e; color: #cdd6f4;
    border-radius: 8px; overflow-x: auto; line-height: 1.5;
  }
  .bubble.bot pre code {
    background: none; padding: 0; color: inherit; font-size: 0.85em;
  }
  .bubble.bot table {
    border-collapse: collapse; margin: 8px 0; font-size: 0.9em; width: 100%;
  }
  .bubble.bot th, .bubble.bot td {
    border: 1px solid #d1d5db; padding: 5px 10px; text-align: left;
  }
  .bubble.bot th { background: #f3f4f6; font-weight: 600; }
  .bubble.bot hr { margin: 10px 0; border: none; border-top: 1px solid #e5e7eb; }
  .bubble.bot a { color: #6366f1; text-decoration: none; }
  .bubble.bot a:hover { text-decoration: underline; }
  .bubble.bot strong { font-weight: 600; }
  .bubble.bot em { font-style: italic; }
  /* KaTeX 公式在气泡内的排版 */
  .bubble.bot .katex { font-size: 1em; }
  .bubble.bot .katex-display { margin: 0.6em 0; overflow-x: auto; overflow-y: hidden; }
</style>
<script src="/static/vendor/marked/marked.min.js"></script>
<link rel="stylesheet" href="/static/vendor/katex/katex.min.css">
<script src="/static/vendor/katex/katex.min.js"></script>
</head>
<body>

<header>
  <div class="header-left">
    <span class="dot"></span>
    智能问答系统
  </div>
  <div id="gen-status">
    <span class="spinner"></span>
    <span id="gen-label">正在思考…</span>
    <span id="gen-timer">0 秒</span>
  </div>
</header>

<button id="mcp-toggle-btn" title="打开MCP配置">MCP配置</button>
<aside id="mcp-sidebar">
  <div class="mcp-side-head">工具与 MCP 配置</div>
  <div class="mcp-side-body">
    <details class="mcp-section">
      <summary>工具概览</summary>
      <div id="mcp-tools-overview" class="mcp-section-body">加载中...</div>
    </details>
    <details class="mcp-section">
      <summary>MCP 服务器</summary>
      <div id="mcp-servers-wrap" class="mcp-section-body">加载中...</div>
    </details>
    <details class="mcp-section">
      <summary>添加 MCP（JSON）</summary>
      <div class="mcp-section-body">
        <div style="margin-bottom:6px;">请输入完整格式：<code>{"mcpServers": {"name": {...}}}</code></div>
        <textarea id="mcp-json-input" class="mcp-json" placeholder='{"mcpServers": {"demo": {"command":"python","args":["/path/server.py"]}}}'></textarea>
        <div class="mcp-actions">
          <button id="mcp-apply-btn">添加并生效</button>
          <span id="mcp-msg"></span>
        </div>
      </div>
    </details>
  </div>
</aside>

<div id="chat-wrap"></div>

<div id="input-area">
  <div id="paste-hint">Ctrl+V 粘贴图片 · Enter 发送 · Shift+Enter 换行</div>
  <div id="image-preview-wrap">
    <img id="image-preview" src="" alt="preview">
    <button id="clear-img" title="移除图片">×</button>
  </div>
  <div id="row">
    <textarea id="text-input" rows="1" placeholder="输入消息…"></textarea>
    <button id="send-btn" title="发送">
      <svg viewBox="0 0 24 24" fill="currentColor">
        <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
      </svg>
    </button>
  </div>
</div>

<script>
const chatWrap = document.getElementById('chat-wrap');
const textInput = document.getElementById('text-input');
const sendBtn  = document.getElementById('send-btn');
const previewWrap = document.getElementById('image-preview-wrap');
const previewImg  = document.getElementById('image-preview');
const clearImgBtn = document.getElementById('clear-img');
const mcpSidebar = document.getElementById('mcp-sidebar');
const mcpToggleBtn = document.getElementById('mcp-toggle-btn');
const mcpToolsOverview = document.getElementById('mcp-tools-overview');
const mcpServersWrap = document.getElementById('mcp-servers-wrap');
const mcpJsonInput = document.getElementById('mcp-json-input');
const mcpApplyBtn = document.getElementById('mcp-apply-btn');
const mcpMsg = document.getElementById('mcp-msg');

let pendingImage = null;   // base64 data-url
let history = [];          // [{role, text, image?}]
let genStartTime = 0;
let genTimerInterval = null;
let generating = false;

// ---- MCP 侧栏 ----
mcpToggleBtn.addEventListener('click', () => {
  const open = mcpSidebar.classList.toggle('open');
  mcpToggleBtn.textContent = open ? '关闭MCP' : 'MCP配置';
});

async function loadMcpConfig() {
  try {
    const res = await fetch('/mcp/config');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    renderMcpOverview(data);
  } catch (e) {
    mcpToolsOverview.textContent = '加载失败: ' + e.message;
    mcpServersWrap.textContent = '加载失败: ' + e.message;
  }
}

function renderMcpOverview(data) {
  const nonMcpTools = Array.isArray(data.nonMcpTools) ? data.nonMcpTools : [];
  const servers = Array.isArray(data.servers) ? data.servers : [];

  if (!nonMcpTools.length) {
    mcpToolsOverview.textContent = '暂无工具信息';
  } else {
    mcpToolsOverview.innerHTML = '';
    nonMcpTools.forEach(t => {
      const d = document.createElement('details');
      d.className = 'mcp-tool-item';
      const s = document.createElement('summary');
      s.textContent = t.name;
      const b = document.createElement('div');
      b.className = 'mcp-tool-body';
      const desc = document.createElement('div');
      desc.textContent = t.description || '无描述';
      const params = document.createElement('pre');
      params.style.whiteSpace = 'pre-wrap';
      params.style.wordBreak = 'break-all';
      params.textContent = JSON.stringify(t.parameters || {}, null, 2);
      b.append(desc, params);
      d.append(s, b);
      mcpToolsOverview.appendChild(d);
    });
  }

  if (!servers.length) {
    mcpServersWrap.textContent = '暂无 MCP 服务器';
    return;
  }
  mcpServersWrap.innerHTML = '';
  servers.forEach(srv => {
    const card = document.createElement('details');
    card.className = 'mcp-server-card';
    const sum = document.createElement('summary');
    sum.textContent = srv.name;
    const pill = document.createElement('span');
    pill.className = 'mcp-pill' + (srv.readonly ? ' readonly' : '');
    pill.textContent = srv.readonly ? '只读' : '可配置';
    sum.appendChild(pill);

    const body = document.createElement('div');
    body.className = 'mcp-server-body';
    const from = document.createElement('div');
    from.textContent = '来源: ' + (srv.source || 'unknown');
    if (!srv.readonly && srv.source === 'user') {
      const delBtn = document.createElement('button');
      delBtn.className = 'mcp-del-btn';
      delBtn.textContent = '删除';
      delBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const ok = window.confirm('确定删除 MCP 服务器：' + srv.name + '？');
        if (!ok) return;
        try {
          delBtn.disabled = true;
          const res = await fetch('/mcp/config/' + encodeURIComponent(srv.name), { method: 'DELETE' });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || ('HTTP ' + res.status));
          mcpMsg.style.color = '#065f46';
          mcpMsg.textContent = '已删除并生效';
          renderMcpOverview(data.data || {});
        } catch (err) {
          mcpMsg.style.color = '#b91c1c';
          mcpMsg.textContent = '删除失败: ' + err.message;
        } finally {
          delBtn.disabled = false;
        }
      });
      body.appendChild(delBtn);
    }
    const cfg = document.createElement('details');
    const cfgSum = document.createElement('summary');
    cfgSum.textContent = '服务器配置';
    const cfgPre = document.createElement('pre');
    cfgPre.style.whiteSpace = 'pre-wrap';
    cfgPre.style.wordBreak = 'break-all';
    cfgPre.textContent = JSON.stringify(srv.config || {}, null, 2);
    cfg.append(cfgSum, cfgPre);

    const toolsWrap = document.createElement('details');
    const toolsSum = document.createElement('summary');
    const toolLen = Array.isArray(srv.tools) ? srv.tools.length : 0;
    toolsSum.textContent = '支持工具（' + toolLen + '）';
    toolsWrap.appendChild(toolsSum);
    const toolsBody = document.createElement('div');
    toolsBody.style.marginTop = '6px';
    if (!toolLen) {
      const empty = document.createElement('div');
      empty.style.fontSize = '12px';
      empty.textContent = '暂无工具（可能尚未连接成功）';
      toolsBody.appendChild(empty);
    } else {
      srv.tools.forEach(t => {
        const td = document.createElement('details');
        td.className = 'mcp-tool-item';
        const ts = document.createElement('summary');
        ts.textContent = t.name;
        const tb = document.createElement('div');
        tb.className = 'mcp-tool-body';
        const fullName = document.createElement('div');
        fullName.textContent = '完整名: ' + (t.fullName || '');
        const desc = document.createElement('div');
        desc.textContent = t.description || '无描述';
        const pp = document.createElement('pre');
        pp.style.whiteSpace = 'pre-wrap';
        pp.style.wordBreak = 'break-all';
        pp.textContent = JSON.stringify(t.parameters || {}, null, 2);
        tb.append(fullName, desc, pp);
        td.append(ts, tb);
        toolsBody.appendChild(td);
      });
    }
    toolsWrap.appendChild(toolsBody);
    body.append(from, cfg, toolsWrap);
    card.append(sum, body);
    mcpServersWrap.appendChild(card);
  });
}

mcpApplyBtn.addEventListener('click', async () => {
  mcpMsg.textContent = '';
  let payload;
  try {
    payload = JSON.parse(mcpJsonInput.value || '{}');
  } catch (e) {
    mcpMsg.style.color = '#b91c1c';
    mcpMsg.textContent = 'JSON 解析失败: ' + e.message;
    return;
  }
  if (!payload || typeof payload !== 'object' || typeof payload.mcpServers !== 'object') {
    mcpMsg.style.color = '#b91c1c';
    mcpMsg.textContent = '格式错误，必须是 {\"mcpServers\": {...}}';
    return;
  }
  try {
    const res = await fetch('/mcp/config', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || ('HTTP ' + res.status));
    mcpMsg.style.color = '#065f46';
    mcpMsg.textContent = '已生效并保存';
    renderMcpOverview(data.data || {});
  } catch (e) {
    mcpMsg.style.color = '#b91c1c';
    mcpMsg.textContent = '提交失败: ' + e.message;
  }
});

loadMcpConfig();

// ---- 自动扩高 textarea ----
textInput.addEventListener('input', () => {
  textInput.style.height = 'auto';
  textInput.style.height = Math.min(textInput.scrollHeight, 160) + 'px';
});

// ---- 粘贴图片 ----
document.addEventListener('paste', e => {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      const file = item.getAsFile();
      const reader = new FileReader();
      reader.onload = ev => {
        pendingImage = ev.target.result;
        previewImg.src = pendingImage;
        previewWrap.style.display = 'block';
      };
      reader.readAsDataURL(file);
      e.preventDefault();
      break;
    }
  }
});

clearImgBtn.addEventListener('click', () => {
  pendingImage = null;
  previewWrap.style.display = 'none';
  previewImg.src = '';
});

// ---- Enter 发送 ----
textInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (!generating) send();
  }
});
sendBtn.addEventListener('click', () => { if (!generating) send(); });

// ---- 发送 ----
async function send() {
  const text = textInput.value.trim();
  if (!text && !pendingImage) return;

  const turn = { role: 'user', text: text || '（图片）', image: pendingImage || null };
  history.push(turn);

  appendUserBubble(turn);
  textInput.value = '';
  textInput.style.height = 'auto';
  pendingImage = null;
  previewWrap.style.display = 'none';
  previewImg.src = '';

  const { answerDiv, thinkContent, details, toolList, toolEls } = appendBotBubble();
  setGenerating(true);

  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({history}),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    let fullText = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const data = JSON.parse(line.slice(5).trim());
        if (data.type === 'snapshot') {
          // 有思考/工具调用时显示折叠块
          if (data.thinking || (data.tool_calls && data.tool_calls.length > 0)) {
            details.style.display = 'block';
          }
          // 更新思考内容
          if (data.thinking) {
            thinkContent.textContent = data.thinking;
            thinkContent.style.display = 'block';
          }
          // 更新工具调用列表
          if (data.tool_calls) {
            updateGenLabel(data.tool_calls);
            data.tool_calls.forEach((tc, i) => {
              if (i < toolEls.length) {
                // 更新已有元素（calling -> done）
                const el = toolEls[i];
                const sum = el.querySelector('summary');
                const statusIcon = sum.querySelector('.status-icon');
                // 更新或补充 args 区块（流式输出中参数会逐步完善）
                if (tc.args) {
                  let argsDiv = el.querySelector('.tool-args-text');
                  if (!argsDiv) {
                    const inner = el.querySelector('.tool-call-inner');
                    if (inner) {
                      const al = document.createElement('div');
                      al.className = 'tool-section-label';
                      al.textContent = '参数';
                      const at = document.createElement('div');
                      at.className = 'tool-args-text';
                      at.textContent = tc.args;
                      inner.insertBefore(at, inner.firstChild);
                      inner.insertBefore(al, inner.firstChild);
                    }
                  } else {
                    argsDiv.textContent = tc.args;
                  }
                }
                if (tc.status === 'done') {
                  statusIcon.textContent = '✓';
                  sum.style.color = '#059669';
                  let resultDiv = el.querySelector('.tool-result-text');
                  if (!resultDiv) {
                    const inner = el.querySelector('.tool-call-inner');
                    if (inner) {
                      const rl = document.createElement('div');
                      rl.className = 'tool-section-label';
                      rl.style.marginTop = '4px';
                      rl.textContent = '结果';
                      resultDiv = document.createElement('div');
                      resultDiv.className = 'tool-result-text';
                      inner.append(rl, resultDiv);
                      if (tc.result_image) {
                        const ri = document.createElement('img');
                        ri.className = 'tool-result-img';
                        ri.src = '/image?path=' + encodeURIComponent(tc.result_image);
                        inner.append(ri);
                      }
                    }
                  }
                  if (resultDiv) resultDiv.textContent = tc.result || '';
                  // 内容填入后检查是否需要展开按钮
                  const body = el.querySelector('.tool-call-body');
                  if (body) applyExpandable(body);
                }
              } else {
                // 新增工具调用元素
                const tcDet = document.createElement('details');
                tcDet.className = 'tool-call-item';

                const tcSum = document.createElement('summary');
                const icon = document.createElement('span');
                icon.className = 'status-icon';
                icon.textContent = tc.status === 'done' ? '✓' : '…';
                tcSum.append(icon, document.createTextNode(' ' + tc.name));
                if (tc.status === 'done') tcSum.style.color = '#059669';

                // body 外壳 + inner 包裹（padding 放里面，外壳控制高度裁剪）
                const body = document.createElement('div');
                body.className = 'tool-call-body';
                const inner = document.createElement('div');
                inner.className = 'tool-call-inner';
                body.appendChild(inner);

                if (tc.args) {
                  const al = document.createElement('div');
                  al.className = 'tool-section-label';
                  al.textContent = '参数';
                  const at = document.createElement('div');
                  at.className = 'tool-args-text';
                  at.textContent = tc.args;
                  inner.append(al, at);
                }
                if (tc.result !== null) {
                  const rl = document.createElement('div');
                  rl.className = 'tool-section-label';
                  rl.style.marginTop = '4px';
                  rl.textContent = '结果';
                  const rt = document.createElement('div');
                  rt.className = 'tool-result-text';
                  rt.textContent = tc.result || '';
                  inner.append(rl, rt);
                  if (tc.result_image) {
                    const ri = document.createElement('img');
                    ri.className = 'tool-result-img';
                    ri.src = '/image?path=' + encodeURIComponent(tc.result_image);
                    inner.append(ri);
                  }
                }

                // 展开/收起按钮（始终追加，CSS 根据 .overflows 控制是否显示）
                const expandBtn = document.createElement('button');
                expandBtn.className = 'tool-expand-btn';
                expandBtn.textContent = '展开全文 ▼';
                expandBtn.addEventListener('click', () => {
                  const expanded = body.classList.toggle('expanded');
                  expandBtn.textContent = expanded ? '收起 ▲' : '展开全文 ▼';
                });

                tcDet.append(tcSum, body, expandBtn);
                toolList.appendChild(tcDet);
                toolEls.push(tcDet);

                // 创建完成后检查溢出
                if (tc.status === 'done') applyExpandable(body);
              }
            });
          }
          // 更新答案区
          if (data.text) {
            answerDiv.classList.remove('thinking');
            fullText = data.text;
            setAnswerContent(answerDiv, fullText);
          }
          chatWrap.scrollTop = chatWrap.scrollHeight;
        } else if (data.type === 'error') {
          answerDiv.classList.remove('thinking');
          answerDiv.textContent = '⚠️ ' + data.text;
        }
      }
    }
    history.push({role: 'assistant', text: fullText});
  } catch(err) {
    answerDiv.classList.remove('thinking');
    answerDiv.textContent = '⚠️ 请求失败: ' + err.message;
  } finally {
    setGenerating(false);
  }
}

// ---- DOM helpers ----
function appendUserBubble(turn) {
  const row = document.createElement('div');
  row.className = 'bubble-row user';

  const av = document.createElement('div');
  av.className = 'avatar user';
  av.textContent = 'U';

  const bub = document.createElement('div');
  bub.className = 'bubble user';

  if (turn.image) {
    const img = document.createElement('img');
    img.className = 'preview';
    img.src = turn.image;
    bub.appendChild(img);
  }
  if (turn.text && turn.text !== '（图片）') {
    bub.appendChild(document.createTextNode(turn.text));
  }

  row.append(av, bub);
  chatWrap.appendChild(row);
  chatWrap.scrollTop = chatWrap.scrollHeight;
}

function appendBotBubble() {
  const row = document.createElement('div');
  row.className = 'bubble-row';

  const av = document.createElement('div');
  av.className = 'avatar bot';
  av.textContent = 'K';

  const bub = document.createElement('div');
  bub.className = 'bubble bot';

  // 折叠块：思考 + 工具调用（初始隐藏）
  const details = document.createElement('details');
  details.className = 'think-block';
  details.style.display = 'none';
  const summary = document.createElement('summary');
  summary.textContent = '思考 · 工具调用';
  const thinkContent = document.createElement('div');
  thinkContent.className = 'think-content';
  thinkContent.style.display = 'none';  // 没有思考内容时不占空间
  const toolList = document.createElement('div');
  details.append(summary, thinkContent, toolList);

  // 答案区
  const answerDiv = document.createElement('div');
  answerDiv.className = 'thinking';
  answerDiv.textContent = '…';

  bub.append(details, answerDiv);
  row.append(av, bub);
  chatWrap.appendChild(row);
  chatWrap.scrollTop = chatWrap.scrollHeight;
  return { answerDiv, thinkContent, details, toolList, toolEls: [] };
}

function setGenerating(v) {
  generating = v;
  sendBtn.disabled = v;
  textInput.disabled = v;
  const statusEl = document.getElementById('gen-status');
  if (v) {
    genStartTime = Date.now();
    genTimerInterval = setInterval(() => {
      const s = Math.floor((Date.now() - genStartTime) / 1000);
      document.getElementById('gen-timer').textContent = s + ' 秒';
    }, 1000);
    statusEl.style.display = 'flex';
    document.getElementById('gen-label').textContent = '正在思考…';
    document.getElementById('gen-timer').textContent = '0 秒';
  } else {
    clearInterval(genTimerInterval);
    statusEl.style.display = 'none';
  }
}

// 根据 tool_calls 更新状态标签
function updateGenLabel(tool_calls) {
  if (!generating) return;
  const calling = tool_calls.find(tc => tc.status === 'calling');
  const label = document.getElementById('gen-label');
  if (calling) {
    label.textContent = '调用 ' + calling.name + '…';
  } else if (tool_calls.length > 0) {
    label.textContent = '正在生成回答…';
  } else {
    label.textContent = '正在思考…';
  }
}

// 检查 tool-call-body 是否溢出，溢出则标记并显示展开按钮
function applyExpandable(bodyEl) {
  if (bodyEl.scrollHeight > bodyEl.clientHeight + 2) {
    bodyEl.classList.add('overflows');
  }
}

// ---- 解析并渲染答案中的 [[IMG:/path]] 和 [[LIMG:doc/img]] + Markdown ----
const LIGHTRAG_IMAGE_BASE = '/api/files/image?file_path=';

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

/** 用占位符保护 Markdown 代码块/行内代码，避免其中的 $ 被当成公式 */
function maskCodeRegions(s) {
  const chunks = [];
  const ph = (i) => '\uE000CODE' + i + '\uE001';
  let out = '';
  let pos = 0;
  while (pos < s.length) {
    if (s.startsWith('```', pos)) {
      const endFence = s.indexOf('```', pos + 3);
      if (endFence === -1) {
        out += s.slice(pos);
        break;
      }
      const block = s.slice(pos, endFence + 3);
      chunks.push(block);
      out += ph(chunks.length - 1);
      pos = endFence + 3;
      continue;
    }
    const tick = s.indexOf('`', pos);
    if (tick === -1) {
      out += s.slice(pos);
      break;
    }
    if (tick > pos) {
      out += s.slice(pos, tick);
      pos = tick;
      continue;
    }
    const endTick = s.indexOf('`', pos + 1);
    if (endTick === -1) {
      out += s.slice(pos);
      break;
    }
    const inline = s.slice(pos, endTick + 1);
    chunks.push(inline);
    out += ph(chunks.length - 1);
    pos = endTick + 1;
  }
  return { text: out, chunks };
}

function unmaskCodeRegions(s, chunks) {
  let r = s;
  for (let i = chunks.length - 1; i >= 0; i--) {
    r = r.split('\uE000CODE' + i + '\uE001').join(chunks[i]);
  }
  return r;
}

/**
 * 提取 $$...$$（块级）与 $...$（行内）公式为占位符，避免 marked 破坏 _ 等字符。
 * 须在代码区域已 mask 之后调用。
 */
function extractMathDelimited(s) {
  const mathChunks = [];
  const ph = (i) => '\uE000MATH' + i + '\uE001';
  let out = '';
  let i = 0;
  while (i < s.length) {
    if (s[i] === '$' && i + 1 < s.length && s[i + 1] === '$') {
      const start = i + 2;
      const close = s.indexOf('$$', start);
      if (close === -1) {
        out += s[i++];
        continue;
      }
      const tex = s.slice(start, close);
      mathChunks.push({ tex: tex.trim(), display: true });
      out += '\n\n' + ph(mathChunks.length - 1) + '\n\n';
      i = close + 2;
      continue;
    }
    if (s[i] === '$') {
      const start = i + 1;
      const close = s.indexOf('$', start);
      if (close === -1) {
        out += s[i++];
        continue;
      }
      const tex = s.slice(start, close);
      mathChunks.push({ tex: tex.trim(), display: false });
      out += ph(mathChunks.length - 1);
      i = close + 1;
      continue;
    }
    out += s[i++];
  }
  return { text: out, mathChunks };
}

function renderMathPlaceholders(html, mathChunks) {
  if (typeof katex === 'undefined' || !mathChunks.length) return html;
  let out = html;
  for (let j = 0; j < mathChunks.length; j++) {
    const { tex, display } = mathChunks[j];
    let rendered;
    try {
      rendered = katex.renderToString(tex, {
        displayMode: display,
        throwOnError: false,
        strict: false,
      });
    } catch (e) {
      rendered = '<span class="inline-img-error">' + escHtml(tex) + '</span>';
    }
    const token = '\uE000MATH' + j + '\uE001';
    out = out.split(token).join(rendered);
  }
  return out;
}

function setAnswerContent(el, text) {
  // 1. 将 [[IMG:path]] 和 [[LIMG:doc/img]] 转为 HTML <img> 标签
  let html = text.replace(/\[\[IMG:([^\]]*)\]\]/g, (_, p) => {
    const imgPath = p.trim();
    const src = '/image?path=' + encodeURIComponent(imgPath);
    return '<span class="inline-img-wrap"><img class="inline-img" src="' + src
      + '" alt="' + escHtml(imgPath) + '" title="' + escHtml(imgPath) + '"></span>';
  });
  html = html.replace(/\[\[LIMG:([^\]]*)\]\]/g, (_, val) => {
    val = val.trim();
    const slashIdx = val.indexOf('/');
    if (slashIdx > 0) {
      const docName = val.substring(0, slashIdx);
      const imageName = val.substring(slashIdx + 1);
      const imgPath = LIGHTRAG_IMAGE_BASE + docName + '/hybrid_auto/images/' + imageName;
      const src = '/image?path=' + encodeURIComponent(imgPath);
      return '<span class="inline-img-wrap"><img class="inline-img" src="' + src
        + '" alt="' + escHtml(imgPath) + '" title="' + escHtml(imgPath) + '"></span>';
    }
    return escHtml(val);
  });
  // 2. 代码块内搭 $ 不误识别；再提取 $...$ / $$...$$，经 marked 后用 KaTeX 回填
  const masked = maskCodeRegions(html);
  const { text: mdWithMathPh, mathChunks } = extractMathDelimited(masked.text);
  html = unmaskCodeRegions(mdWithMathPh, masked.chunks);
  html = marked.parse(html, { breaks: true });
  html = renderMathPlaceholders(html, mathChunks);
  el.innerHTML = html;
  // 3. 为内嵌图片绑定点击放大 + 加载失败处理
  el.querySelectorAll('img.inline-img').forEach(img => {
    img.addEventListener('click', () => window.open(img.src, '_blank'));
    img.addEventListener('error', () => {
      const wrap = img.closest('.inline-img-wrap');
      if (wrap) {
        const errSpan = document.createElement('span');
        errSpan.className = 'inline-img-error';
        errSpan.textContent = '\u26a0 图片不可用: ' + img.alt;
        wrap.innerHTML = '';
        wrap.appendChild(errSpan);
      }
    });
  });
}
</script>
</body>
</html>
"""

@app.get('/', response_class=HTMLResponse)
async def index():
    return HTML


if __name__ == '__main__':
    port = int(os.getenv('PORT', 31074))
    print(f'访问地址: http://localhost:{port}')
    uvicorn.run(app, host='0.0.0.0', port=port)
