"""Tool for reading local image or document files."""
import os
from typing import List, Union

from qwen_agent.llm.schema import ContentItem
from qwen_agent.tools.base import BaseTool, register_tool
from qwen_agent.tools.simple_doc_parser import PARSER_SUPPORTED_FILE_TYPES, SimpleDocParser, get_plain_doc
from qwen_agent.utils.tokenization_qwen import count_tokens

IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'tiff', 'tif'}

# Maximum tokens returned for document content (~4000 chars worth)
DOC_MAX_TOKENS = 4000


@register_tool('read_local_file')
class ReadLocalFile(BaseTool):
    description = (
        '读取本地文件的内容。支持图片（png/jpg/jpeg/gif/bmp/webp/tiff）和文档'
        f'（{"/".join(PARSER_SUPPORTED_FILE_TYPES)}）。'
        '图片会直接展示给模型；文档会提取文本内容并在超过限制时截断返回。'
    )
    parameters = {
        'type': 'object',
        'properties': {
            'path': {
                'type': 'string',
                'description': '要读取的本地文件的绝对路径或相对路径',
            }
        },
        'required': ['path'],
    }

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self._doc_parser = SimpleDocParser()

    def call(self, params: Union[str, dict], **kwargs) -> Union[str, List[ContentItem]]:
        params = self._verify_json_format_args(params)
        path = params['path']

        path = os.path.expanduser(path)
        if not os.path.isabs(path):
            path = os.path.abspath(path)

        if not os.path.exists(path):
            return f'错误：文件不存在：{path}'
        if not os.path.isfile(path):
            return f'错误：路径不是一个文件：{path}'

        ext = path.rsplit('.', 1)[-1].lower() if '.' in path else ''

        if ext in IMAGE_EXTENSIONS:
            return [ContentItem(image=path)]

        doc_ext = ext if ext in PARSER_SUPPORTED_FILE_TYPES else None
        if doc_ext is None:
            return (
                f'错误：不支持的文件类型 ".{ext}"。'
                f'支持的图片格式：{", ".join(sorted(IMAGE_EXTENSIONS))}；'
                f'支持的文档格式：{", ".join(PARSER_SUPPORTED_FILE_TYPES)}。'
            )

        try:
            parsed = self._doc_parser.call({'url': path})
        except Exception as e:
            return f'文档解析失败：{e}'

        if isinstance(parsed, list):
            text = get_plain_doc(parsed)
        else:
            text = str(parsed)

        tokens = count_tokens(text)
        if tokens > DOC_MAX_TOKENS:
            # Truncate by characters proportionally
            ratio = DOC_MAX_TOKENS / tokens
            limit = max(1, int(len(text) * ratio))
            text = text[:limit]
            text += f'\n\n[内容过长，已截断。原文约 {tokens} tokens，当前显示约 {DOC_MAX_TOKENS} tokens。]'

        return text
