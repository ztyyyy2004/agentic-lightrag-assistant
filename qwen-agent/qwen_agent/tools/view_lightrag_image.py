"""Tool for viewing images from the LightRAG knowledge base by doc name and image name."""
import os
from typing import List, Union

from qwen_agent.llm.schema import ContentItem
from qwen_agent.tools.base import BaseTool, register_tool

LIGHTRAG_IMAGE_BASE = os.getenv('LIGHTRAG_IMAGE_BASE', './mineru_output')


@register_tool('view_lightrag_image')
class ViewLightragImage(BaseTool):
    description = (
        '查看 LightRAG 知识库中的图片。只需提供文档名称和图片文件名，无需完整路径。'
        '图片路径会自动拼接为：'
        f'{LIGHTRAG_IMAGE_BASE}{{doc_name}}/hybrid_auto/images/{{image_name}}'
    )
    parameters = {
        'type': 'object',
        'properties': {
            'doc_name': {
                'type': 'string',
                'description': '文档名称（对应 mineru_output 下的目录名）',
            },
            'image_name': {
                'type': 'string',
                'description': '图片文件名（如 xxx.png、xxx.jpg）',
            },
        },
        'required': ['doc_name', 'image_name'],
    }

    def call(self, params: Union[str, dict], **kwargs) -> Union[str, List[ContentItem]]:
        params = self._verify_json_format_args(params)
        doc_name = params['doc_name'].strip()
        image_name = params['image_name'].strip()

        if not doc_name:
            return '错误：doc_name 不能为空'
        if not image_name:
            return '错误：image_name 不能为空'

        full_path = os.path.join(
            LIGHTRAG_IMAGE_BASE, doc_name, 'hybrid_auto', 'images', image_name
        )

        if not os.path.exists(full_path):
            return f'错误：图片文件不存在：{full_path}'
        if not os.path.isfile(full_path):
            return f'错误：路径不是一个文件：{full_path}'

        return [ContentItem(image=full_path)]
