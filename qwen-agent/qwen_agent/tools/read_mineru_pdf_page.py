"""Tool for reading one PDF page from existing MinerU outputs."""
import json
import os
from typing import Any, List, Union

from qwen_agent.llm.schema import ContentItem
from qwen_agent.tools.base import BaseTool, register_tool

MINERU_OUTPUT_BASE = os.getenv('MINERU_OUTPUT_BASE', './mineru_output')


def _collect_text(value: Any) -> List[str]:
    texts: List[str] = []
    if isinstance(value, str):
        if value.strip():
            texts.append(value.strip())
        return texts
    if isinstance(value, list):
        for item in value:
            texts.extend(_collect_text(item))
        return texts
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'bbox':
                continue
            if key == 'type' and isinstance(item, str):
                continue
            texts.extend(_collect_text(item))
    return texts


@register_tool('read_mineru_pdf_page')
class ReadMineruPdfPage(BaseTool):
    description = (
        '读取指定 PDF 的某一页 MinerU 解析结果。输入 PDF 路径和页码（从 1 开始），'
        '返回该页的文字内容以及该页包含的图片。'
    )
    parameters = {
        'type': 'object',
        'properties': {
            'pdf_path': {
                'type': 'string',
                'description': 'PDF 文件路径（绝对路径或相对路径）',
            },
            'page': {
                'type': 'integer',
                'description': '要读取的页码，从 1 开始',
                'minimum': 1,
            },
        },
        'required': ['pdf_path', 'page'],
    }

    def call(self, params: Union[str, dict], **kwargs) -> Union[str, List[ContentItem]]:
        params = self._verify_json_format_args(params)
        pdf_path = str(params['pdf_path']).strip()
        page = int(params['page'])

        if not pdf_path:
            return '错误：pdf_path 不能为空'
        if page < 1:
            return '错误：page 必须大于等于 1'

        pdf_path = os.path.expanduser(pdf_path)
        if not os.path.isabs(pdf_path):
            pdf_path = os.path.abspath(pdf_path)
        if not pdf_path.lower().endswith('.pdf'):
            return f'错误：仅支持 PDF 文件：{pdf_path}'
        if not os.path.exists(pdf_path):
            return f'错误：PDF 文件不存在：{pdf_path}'
        if not os.path.isfile(pdf_path):
            return f'错误：路径不是一个文件：{pdf_path}'

        doc_name = os.path.splitext(os.path.basename(pdf_path))[0]
        hybrid_dir = os.path.join(MINERU_OUTPUT_BASE, doc_name, 'hybrid_auto')
        content_list_path = os.path.join(hybrid_dir, f'{doc_name}_content_list_v2.json')

        if not os.path.exists(content_list_path):
            return (
                '错误：未找到对应的 MinerU 解析结果：'
                f'{content_list_path}。请确认 PDF 文件名与 mineru_output 下的文档目录名一致。'
            )

        try:
            with open(content_list_path, 'r', encoding='utf-8') as f:
                content_items = json.load(f)
        except Exception as e:
            return f'错误：读取 MinerU 解析结果失败：{e}'

        target_page_idx = page - 1
        if content_items and isinstance(content_items[0], list):
            if target_page_idx >= len(content_items):
                return f'错误：页码超出范围。当前文档共有 {len(content_items)} 页，请求页码为 {page}'
            page_items = content_items[target_page_idx]
        else:
            page_items = [item for item in content_items if isinstance(item, dict) and item.get('page_idx') == target_page_idx]
            if not page_items:
                page_indices = sorted({item.get('page_idx') for item in content_items if isinstance(item, dict) and item.get('page_idx') is not None})
                if page_indices:
                    max_page = max(page_indices) + 1
                    return f'错误：页码超出范围。当前文档共有 {max_page} 页，请求页码为 {page}'
                return f'错误：MinerU 结果中未找到任何分页内容：{content_list_path}'

        text_parts = []
        image_blocks = []
        for item in page_items:
            if not isinstance(item, dict):
                continue
            item_type = item.get('type')
            if item_type == 'image':
                rel_path = ''
                caption = ''
                footnote = ''
                if isinstance(item.get('img_path'), str):
                    rel_path = item.get('img_path', '').strip()
                    caption = ' '.join([x.strip() for x in item.get('image_caption', []) if isinstance(x, str) and x.strip()])
                    footnote = ' '.join([x.strip() for x in item.get('image_footnote', []) if isinstance(x, str) and x.strip()])
                else:
                    content = item.get('content', {}) if isinstance(item.get('content'), dict) else {}
                    image_source = content.get('image_source', {}) if isinstance(content.get('image_source'), dict) else {}
                    rel_path = str(image_source.get('path', '')).strip()
                    caption = ' '.join(_collect_text(content.get('image_caption', [])))
                    footnote = ' '.join(_collect_text(content.get('image_footnote', [])))
                if not rel_path:
                    continue
                abs_path = os.path.join(hybrid_dir, rel_path)
                image_blocks.append({
                    'path': abs_path,
                    'caption': caption,
                    'footnote': footnote,
                })
                continue

            text_candidates = []
            if isinstance(item.get('text'), str):
                text_candidates = [item.get('text', '').strip()]
            elif isinstance(item.get('content'), dict):
                text_candidates = _collect_text(item.get('content'))
            clean_parts = [t for t in text_candidates if isinstance(t, str) and t.strip()]
            if clean_parts:
                text_parts.append(' '.join(clean_parts))

        summary_lines = [
            f'PDF: {pdf_path}',
            f'页码: {page}',
            '',
            '文字内容：',
            '\n\n'.join(text_parts) if text_parts else '（本页没有可提取文字）',
        ]

        if image_blocks:
            summary_lines.extend(['', f'本页图片数：{len(image_blocks)}'])
            for idx, img in enumerate(image_blocks, start=1):
                summary_lines.append(f'图片 {idx}: {img["path"]}')
                if img['caption']:
                    summary_lines.append(f'说明：{img["caption"]}')
                if img['footnote']:
                    summary_lines.append(f'注释：{img["footnote"]}')
        else:
            summary_lines.extend(['', '本页图片数：0'])

        result: List[ContentItem] = [ContentItem(text='\n'.join(summary_lines))]
        for img in image_blocks:
            if os.path.exists(img['path']) and os.path.isfile(img['path']):
                result.append(ContentItem(image=img['path']))

        return result
